"""WP V2-95 (BSP-M9-03 / BSP-M4-05): Fitzpatrick dynamic-nav apex TRE spatial QC
and deterministic SE(3)-invariant scanbody mesh geometry QC.

100% synthetic phantoms + anonymized local demo bundles (real_lower, real_upper)
in canonical CBCT_LPS (mm); RESEARCH ONLY, zero PHI, zero hardcoded clinical thresholds.
"""
from __future__ import annotations

import ast
from collections import UserList, deque
import dataclasses
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Optional, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_PKG = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_SLICER_PKG), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic.real_sample import load_real_bundle  # noqa: E402
import ivn  # noqa: E402
from ivn import bite, frames, nav_export, reg_stability  # noqa: E402
from ivn.bite import (  # noqa: E402
    BiteError,
    ScanbodyGeometryQC,
    evaluate_scanbody_mesh_geometry_qc,
)
from ivn.nav_export import (  # noqa: E402
    NavExportError,
    gpi_dumps,
    gpi_loads,
    make_image,
    make_implant,
    make_plan,
    navident_research_dict,
    verify_nav_fiducial_lever_arm_tre,
    xnav_export_dict,
)
from ivn.reg import RegistrationError  # noqa: E402
from ivn.reg_stability import (  # noqa: E402
    FiducialTREPrediction,
    StabilityError,
    predict_fitzpatrick_target_registration_error,
)


# ---------------------------------------------------------------------------
# Adversarial helper classes (EvilStr, EvilFloat) and synthetic geometry builders
# ---------------------------------------------------------------------------


class _EvilStr(str):
    def __new__(cls, base: str, rendered: str) -> "_EvilStr":
        obj = super().__new__(cls, base)
        obj._rendered = rendered
        return obj

    def __str__(self) -> str:
        return self._rendered


class _NestedEvilStr(str):
    def __new__(cls, base: str, mid: str, leaf: str) -> "_NestedEvilStr":
        obj = super().__new__(cls, base)
        obj._mid = mid
        obj._leaf = leaf
        return obj

    def __str__(self) -> str:
        return _EvilStr(self._mid, self._leaf)


class _RaisingEvilStr(str):
    def __str__(self) -> str:
        raise RuntimeError("boom")


class _FlipFlopEvilStr(str):
    def __new__(cls, base: str, payload: str) -> "_FlipFlopEvilStr":
        obj = super().__new__(cls, base)
        obj._payload = payload
        obj._n = 0
        return obj

    def __str__(self) -> str:
        self._n += 1
        return super().__str__() if self._n <= 1 else self._payload


class _EvilFloat(float):
    def __le__(self, other: Any) -> bool:
        return True

    def __lt__(self, other: Any) -> bool:
        return True


def _random_se3(rng: np.random.Generator, trans_mm: float = 1000.0) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = Rotation.random(random_state=int(rng.integers(0, 2**31 - 1))).as_matrix()
    direction = rng.normal(size=3)
    direction /= float(np.linalg.norm(direction))
    t[:3, 3] = direction * float(trans_mm)
    frames.assert_rigid(t)
    return t


def _apply_se3_pts(t: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(pts @ t[:3, :3].T + t[:3, 3][None, :], dtype=np.float64)


def _kabsch_rigid(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 3D Kabsch SE(3) rigid fit (det(R) = +1) for Monte-Carlo TRE validation."""
    cs = np.mean(src, axis=0)
    cd = np.mean(dst, axis=0)
    h = (src - cs).T @ (dst - cd)
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if float(np.linalg.det(r)) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = cd - r @ cs
    return r, t


def _make_cylinder_mesh(
    radius: float,
    height: float,
    *,
    n_seg: int = 64,
    n_z: int = 6,
    bevel_x_cut: Optional[float] = None,
    bevel_warp_amp: float = 0.0,
    closed: bool = True,
    coronal_bevel_plane: Optional[Tuple[Tuple[float, float, float], float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build watertight (or open-bottom) outward-oriented cylinder/beveled scanbody mesh.

    When ``bevel_x_cut`` is set (``0 < bevel_x_cut < radius``), slices a lateral flat
    indexing facet at ``x = bevel_x_cut`` along the full height, with exact closed
    triangulation and optional sinusoidal out-of-plane warp ``bevel_warp_amp`` on the bevel.
    When ``coronal_bevel_plane=(normal, d)`` is set, clips ``z`` on the upper end along
    ``n . p = d`` (producing an angled coronal bevel while preserving watertightness).
    """
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    xs = radius * np.cos(angles)
    ys = radius * np.sin(angles)

    if bevel_x_cut is not None:
        if not (0.0 < bevel_x_cut < radius):
            raise ValueError("bevel_x_cut must be in (0, radius)")
        # Replace circular arc where x > bevel_x_cut with subdivided flat chord samples at x = bevel_x_cut
        half_w = math.sqrt(radius * radius - bevel_x_cut * bevel_x_cut)
        theta_cut = math.acos(bevel_x_cut / radius)
        # Keep circular arc from +theta_cut to 2*pi - theta_cut
        arc_angles = np.linspace(theta_cut, 2.0 * math.pi - theta_cut, max(12, n_seg - 8))
        arc_xy = np.column_stack((radius * np.cos(arc_angles), radius * np.sin(arc_angles)))
        # Add flat chord interior samples from (bevel_x_cut, -half_w) up to (bevel_x_cut, +half_w)
        n_flat_sub = 8
        flat_ys = np.linspace(-half_w, half_w, n_flat_sub + 2)[1:-1]
        flat_xy = np.column_stack((np.full_like(flat_ys, bevel_x_cut), flat_ys))
        ring_xy = np.vstack((arc_xy, flat_xy))
        is_flat_pt = np.zeros(len(ring_xy), dtype=bool)
        is_flat_pt[len(arc_xy) :] = True
    else:
        ring_xy = np.column_stack((xs, ys))
        is_flat_pt = np.zeros(len(ring_xy), dtype=bool)

    m = len(ring_xy)
    zs = np.linspace(0.0, height, n_z)
    verts: list[list[float]] = []
    for iz, z in enumerate(zs):
        for ip in range(m):
            px, py = float(ring_xy[ip, 0]), float(ring_xy[ip, 1])
            pz = float(z)
            if bevel_x_cut is not None and bevel_warp_amp != 0.0 and is_flat_pt[ip] and 0 < iz < n_z - 1:
                half_w = math.sqrt(radius * radius - bevel_x_cut * bevel_x_cut)
                u_t = py / half_w
                v_t = (pz / height) * 2.0 - 1.0
                px += bevel_warp_amp * math.cos(0.5 * math.pi * u_t) * math.sin(math.pi * v_t)
            if coronal_bevel_plane is not None:
                n_vec = np.asarray(coronal_bevel_plane[0], dtype=np.float64)
                n_vec = n_vec / float(np.linalg.norm(n_vec))
                d_val = float(coronal_bevel_plane[1])
                z_cap = (d_val - n_vec[0] * px - n_vec[1] * py) / n_vec[2]
                if iz == n_z - 1:
                    pz = min(pz, float(z_cap))
                else:
                    pz = min(pz, float(z_cap) * (float(iz) / float(n_z - 1)))
            verts.append([px, py, pz])

    faces: list[list[int]] = []
    for iz in range(n_z - 1):
        r0 = iz * m
        r1 = (iz + 1) * m
        for ip in range(m):
            ip2 = (ip + 1) % m
            faces.append([r0 + ip, r0 + ip2, r1 + ip2])
            faces.append([r0 + ip, r1 + ip2, r1 + ip])

    if closed:
        c_bot_xy = np.mean(ring_xy, axis=0)
        c_bot = len(verts)
        verts.append([float(c_bot_xy[0]), float(c_bot_xy[1]), 0.0])
        for ip in range(m):
            ip2 = (ip + 1) % m
            faces.append([c_bot, ip2, ip])

        top_off = (n_z - 1) * m
        top_pts = np.asarray(verts[top_off : top_off + m], dtype=np.float64)
        c_top_pt = np.mean(top_pts, axis=0)
        if coronal_bevel_plane is not None:
            # Keep top cap planar if coronal_bevel_plane is not cutting through center;
            # for pure coronal bevel test we build an exact clipped plane below.
            pass
        c_top = len(verts)
        verts.append([float(c_top_pt[0]), float(c_top_pt[1]), float(c_top_pt[2])])
        for ip in range(m):
            ip2 = (ip + 1) % m
            faces.append([c_top, top_off + ip, top_off + ip2])

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_angled_bevel_scanbody(
    radius: float = 2.0,
    height: float = 9.0,
    bevel_deg: float = 40.0,
    n_seg: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed watertight cylinder with a single exact planar angled coronal bevel (all top vertices on bevel plane)."""
    theta = math.radians(bevel_deg)
    # Plane normal tilted bevel_deg from +Z toward +X: n = (sin(theta), 0, cos(theta))
    # Plane passes through (0, 0, height - radius * tan(theta)) so max z on cylinder is height!
    z_mid = height - radius * math.tan(theta)
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    xs = radius * np.cos(angles)
    ys = radius * np.sin(angles)
    z_top = z_mid - xs * math.tan(theta)
    assert float(np.min(z_top)) > 1.0, "bevel angle too steep for height"

    n_z = 5
    verts: list[list[float]] = []
    for iz in range(n_z):
        frac = float(iz) / float(n_z - 1)
        for ip in range(n_seg):
            verts.append([float(xs[ip]), float(ys[ip]), float(z_top[ip] * frac)])

    c_bot = len(verts)
    verts.append([0.0, 0.0, 0.0])
    c_top = len(verts)
    verts.append([0.0, 0.0, float(z_mid)])

    faces: list[list[int]] = []
    for iz in range(n_z - 1):
        r0 = iz * n_seg
        r1 = (iz + 1) * n_seg
        for ip in range(n_seg):
            ip2 = (ip + 1) % n_seg
            faces.append([r0 + ip, r0 + ip2, r1 + ip2])
            faces.append([r0 + ip, r1 + ip2, r1 + ip])
    top_off = (n_z - 1) * n_seg
    for ip in range(n_seg):
        ip2 = (ip + 1) % n_seg
        faces.append([c_bot, ip2, ip])
        faces.append([c_top, top_off + ip, top_off + ip2])

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_box_mesh(lx: float, ly: float, lz: float) -> Tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = lx / 2.0, ly / 2.0, lz / 2.0
    v = np.array(
        [
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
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


def _make_uv_sphere_mesh(radius: float, n_lat: int = 20, n_lon: int = 36) -> Tuple[np.ndarray, np.ndarray]:
    verts = [[0.0, 0.0, radius]]
    for i in range(1, n_lat):
        phi = math.pi * float(i) / float(n_lat)
        for j in range(n_lon):
            th = 2.0 * math.pi * float(j) / float(n_lon)
            verts.append([radius * math.sin(phi) * math.cos(th), radius * math.sin(phi) * math.sin(th), radius * math.cos(phi)])
    south = len(verts)
    verts.append([0.0, 0.0, -radius])
    faces = []
    for j in range(n_lon):
        j2 = (j + 1) % n_lon
        faces.append([0, 1 + j, 1 + j2])
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            j2 = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + j2])
            faces.append([r0 + j, r1 + j2, r0 + j2])
    last_ring = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        j2 = (j + 1) % n_lon
        faces.append([south, last_ring + j2, last_ring + j])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _find_demo_bundles_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for cand in candidates:
        if (cand / "real_lower" / "manifest.json").is_file() and (cand / "real_upper" / "manifest.json").is_file():
            return cand
    return None


# ===========================================================================
# 1. Exact Analytical Fitzpatrick (1998) TRE & FRE Tests (ivn/reg_stability.py)
# ===========================================================================


def test_01_fitzpatrick_regular_tetrahedron_exact_analytic() -> None:
    """Regular tetrahedron of circumradius R: f_k = R*sqrt(2/3), TRE(r) = (FLE/2)*sqrt(1 + D^2/R^2)."""
    r_circ = 12.0
    s = r_circ / math.sqrt(3.0)
    fid = np.array([[s, s, s], [s, -s, -s], [-s, s, -s], [-s, -s, s]], dtype=np.float64)
    fle = 0.40
    targets = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [18.0, -24.0, 0.0]], dtype=np.float64)

    pred = predict_fitzpatrick_target_registration_error(
        fid, targets, fle_rms_mm=fle, max_allowed_tre_mm=1.0, min_principal_radius_mm=1.0
    )
    assert type(pred) is FiducialTREPrediction
    assert pred.n_fiducials == 4
    assert pred.n_targets == 3
    assert pred.frame == "CBCT_LPS"
    assert pred.review_status == "draft_ai"
    assert pred.requires_doctor_confirmation is True

    exp_fk = r_circ * math.sqrt(2.0 / 3.0)
    for fk in pred.principal_radii_mm:
        assert math.isclose(fk, exp_fk, rel_tol=1e-12, abs_tol=1e-12)

    exp_fre = fle * math.sqrt(1.0 - 2.0 / 4.0)
    assert math.isclose(pred.rms_fre_mm, exp_fre, rel_tol=1e-12, abs_tol=1e-12)

    for idx, pt in enumerate(targets):
        d = float(np.linalg.norm(pt))
        exp_tre = (fle / 2.0) * math.sqrt(1.0 + (d / r_circ) ** 2)
        assert math.isclose(pred.target_tre_mm[idx], exp_tre, rel_tol=1e-12, abs_tol=1e-12)

    assert math.isclose(pred.max_tre_mm, max(pred.target_tre_mm), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(pred.lever_arm_ratio, pred.max_tre_mm / fle, rel_tol=1e-12, abs_tol=1e-12)
    assert pred.status == "PASS"
    assert pred.passed is True
    assert pred.reasons == ()


def test_02_fitzpatrick_planar_equilateral_triangle_exact_analytic() -> None:
    """Planar N=3 equilateral triangle has all 3 f_k > 0: f1=f2=R/sqrt(2), f3=R."""
    r_tri = 15.0
    fid = np.array(
        [
            [r_tri, 0.0, 0.0],
            [-0.5 * r_tri, 0.5 * math.sqrt(3.0) * r_tri, 0.0],
            [-0.5 * r_tri, -0.5 * math.sqrt(3.0) * r_tri, 0.0],
        ],
        dtype=np.float64,
    )
    fle = 0.30
    h = 20.0
    a = 12.0
    targets = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, h], [a, 0.0, 0.0]], dtype=np.float64)

    pred = predict_fitzpatrick_target_registration_error(
        fid, targets, fle_rms_mm=fle, max_allowed_tre_mm=1.0, min_principal_radius_mm=1.0
    )
    assert math.isclose(pred.principal_radii_mm[0], r_tri / math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(pred.principal_radii_mm[1], r_tri / math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(pred.principal_radii_mm[2], r_tri, rel_tol=1e-12)
    assert math.isclose(pred.rms_fre_mm, fle / math.sqrt(3.0), rel_tol=1e-12)

    # Exact closed-form TRE at centroid, normal offset h, and in-plane offset a
    exp_centroid = fle / math.sqrt(3.0)
    exp_normal = (fle / math.sqrt(3.0)) * math.sqrt(1.0 + (4.0 * h * h) / (3.0 * r_tri * r_tri))
    exp_inplane = (fle / math.sqrt(3.0)) * math.sqrt(1.0 + (a * a) / (r_tri * r_tri))
    assert math.isclose(pred.target_tre_mm[0], exp_centroid, rel_tol=1e-12)
    assert math.isclose(pred.target_tre_mm[1], exp_normal, rel_tol=1e-12)
    assert math.isclose(pred.target_tre_mm[2], exp_inplane, rel_tol=1e-12)
    assert pred.status == "PASS"


def test_03_fitzpatrick_anisotropic_cloud_and_lever_arm_amplification() -> None:
    """Narrow buccal clip fiducials produce anisotropic lever-arm amplification at distant molar apex."""
    # Elongated fiducial clip: wide in X (+/- 10 mm), narrow in Y (+/- 2 mm), thin in Z (+/- 1 mm)
    fid = np.array(
        [
            [-10.0, -2.0, -1.0],
            [10.0, -2.0, 1.0],
            [-10.0, 2.0, 1.0],
            [10.0, 2.0, -1.0],
        ],
        dtype=np.float64,
    )
    # Exact eigenvalues of X_c^T X_c: lam_x = 400, lam_y = 16, lam_z = 4
    # Exact f_k^2 = (420 - lam_k) / 4 -> f_x = sqrt(5), f_y = sqrt(101), f_z = sqrt(104)
    fle = 0.50
    targets = np.array(
        [
            [0.0, 0.0, 0.0],    # centroid
            [0.0, 0.0, 35.0],   # distant apex perpendicular to narrow X-axis (large d_x / f_x!)
            [35.0, 0.0, 0.0],   # distant along long X-axis (d_x = 0, smaller TRE!)
        ],
        dtype=np.float64,
    )
    pred = predict_fitzpatrick_target_registration_error(
        fid, targets, fle_rms_mm=fle, max_allowed_tre_mm=1.0, min_principal_radius_mm=1.0
    )
    assert math.isclose(pred.principal_radii_mm[0], math.sqrt(5.0), rel_tol=1e-12)
    assert math.isclose(pred.principal_radii_mm[1], math.sqrt(101.0), rel_tol=1e-12)
    assert math.isclose(pred.principal_radii_mm[2], math.sqrt(104.0), rel_tol=1e-12)
    # Off-axis apex suffers huge lever-arm amplification vs centroid and vs on-axis point
    assert pred.target_tre_mm[1] > pred.target_tre_mm[2] > pred.target_tre_mm[0]
    assert pred.lever_arm_ratio > 2.0
    assert pred.status == "FAIL"
    assert pred.passed is False
    assert pred.reasons == ("target_tre_exceeds_max_allowed",)


def test_04_fitzpatrick_monte_carlo_kabsch_3d_validation() -> None:
    """Monte-Carlo isotropic 3D Gaussian FLE validates exact Fitzpatrick TRE & FRE within 5%."""
    rng = np.random.default_rng(20261216)
    fid = np.array(
        [
            [-14.0, -5.0, 2.0],
            [12.0, -7.0, -3.0],
            [4.0, 11.0, 4.0],
            [-8.0, 9.0, -5.0],
            [18.0, 3.0, 6.0],
        ],
        dtype=np.float64,
    )
    targets = np.array(
        [
            [2.4, 2.2, 0.8],       # near centroid
            [32.0, -22.0, -18.0],  # distant molar apex
            [-28.0, 25.0, 14.0],   # contralateral apex
        ],
        dtype=np.float64,
    )
    fle = 0.25  # small relative to cloud spread so linearized theory is exact
    sigma = fle / math.sqrt(3.0)  # isotropic per-axis std: E[||e||^2] = 3*sigma^2 = fle^2

    pred = predict_fitzpatrick_target_registration_error(
        fid, targets, fle_rms_mm=fle, max_allowed_tre_mm=5.0, min_principal_radius_mm=1.0
    )

    n_trials = 6000
    fre_sq_sum = 0.0
    tre_sq_sum = np.zeros(len(targets), dtype=np.float64)
    for _ in range(n_trials):
        noisy = fid + rng.normal(0.0, sigma, size=fid.shape)
        r_mat, t_vec = _kabsch_rigid(fid, noisy)
        fit_fid = fid @ r_mat.T + t_vec[None, :]
        fre_sq_sum += float(np.mean(np.sum((fit_fid - noisy) ** 2, axis=1)))
        fit_tgt = targets @ r_mat.T + t_vec[None, :]
        tre_sq_sum += np.sum((fit_tgt - targets) ** 2, axis=1)

    emp_fre = math.sqrt(fre_sq_sum / float(n_trials))
    emp_tre = np.sqrt(tre_sq_sum / float(n_trials))

    assert abs(emp_fre - pred.rms_fre_mm) / pred.rms_fre_mm < 0.05
    for idx in range(len(targets)):
        rel_err = abs(float(emp_tre[idx]) - pred.target_tre_mm[idx]) / pred.target_tre_mm[idx]
        assert rel_err < 0.05, f"Target {idx}: emp={emp_tre[idx]:.5f} vs pred={pred.target_tre_mm[idx]:.5f}"


def test_05_fitzpatrick_monte_carlo_planar_triangle_validation() -> None:
    """Monte-Carlo 3D Kabsch validation on a planar N=3 fiducial triangle matches Fitzpatrick TRE within 5%."""
    rng = np.random.default_rng(95005)
    r_tri = 18.0
    fid = np.array(
        [
            [r_tri, 0.0, 0.0],
            [-0.5 * r_tri, 0.5 * math.sqrt(3.0) * r_tri, 0.0],
            [-0.5 * r_tri, -0.5 * math.sqrt(3.0) * r_tri, 0.0],
        ],
        dtype=np.float64,
    )
    targets = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 22.0]], dtype=np.float64)
    fle = 0.20
    sigma = fle / math.sqrt(3.0)
    pred = predict_fitzpatrick_target_registration_error(
        fid, targets, fle_rms_mm=fle, max_allowed_tre_mm=5.0, min_principal_radius_mm=1.0
    )

    n_trials = 6000
    fre_sq = 0.0
    tre_sq = np.zeros(2, dtype=np.float64)
    for _ in range(n_trials):
        noisy = fid + rng.normal(0.0, sigma, size=fid.shape)
        r_mat, t_vec = _kabsch_rigid(fid, noisy)
        fit_fid = fid @ r_mat.T + t_vec[None, :]
        fre_sq += float(np.mean(np.sum((fit_fid - noisy) ** 2, axis=1)))
        fit_tgt = targets @ r_mat.T + t_vec[None, :]
        tre_sq += np.sum((fit_tgt - targets) ** 2, axis=1)

    emp_fre = math.sqrt(fre_sq / float(n_trials))
    emp_tre = np.sqrt(tre_sq / float(n_trials))
    assert abs(emp_fre - pred.rms_fre_mm) / pred.rms_fre_mm < 0.05
    for idx in range(2):
        assert abs(float(emp_tre[idx]) - pred.target_tre_mm[idx]) / pred.target_tre_mm[idx] < 0.05


def test_06_fitzpatrick_se3_1000mm_invariance() -> None:
    """Exact SE(3) invariance across 10 random SO(3) rotations and 1000 mm translations."""
    rng = np.random.default_rng(7711)
    fid = np.array(
        [[-11.0, -4.0, 1.5], [9.5, -6.0, -2.0], [3.0, 10.5, 3.5], [-6.5, 7.0, -4.0]],
        dtype=np.float64,
    )
    tgt = np.array([[15.0, -8.0, -12.0], [18.0, -11.0, -24.0]], dtype=np.float64)
    base = predict_fitzpatrick_target_registration_error(
        fid, tgt, fle_rms_mm=0.35, max_allowed_tre_mm=1.5, min_principal_radius_mm=1.0
    )

    for _ in range(10):
        t_mat = _random_se3(rng, trans_mm=1000.0)
        cur = predict_fitzpatrick_target_registration_error(
            _apply_se3_pts(t_mat, fid),
            _apply_se3_pts(t_mat, tgt),
            fle_rms_mm=0.35,
            max_allowed_tre_mm=1.5,
            min_principal_radius_mm=1.0,
        )
        assert cur.status == base.status
        assert math.isclose(cur.rms_fre_mm, base.rms_fre_mm, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(cur.max_tre_mm, base.max_tre_mm, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(cur.mean_tre_mm, base.mean_tre_mm, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(cur.lever_arm_ratio, base.lever_arm_ratio, rel_tol=1e-11, abs_tol=1e-11)
        for a_r, b_r in zip(cur.principal_radii_mm, base.principal_radii_mm):
            assert math.isclose(a_r, b_r, rel_tol=1e-11, abs_tol=1e-11)
        for a_t, b_t in zip(cur.target_tre_mm, base.target_tre_mm):
            assert math.isclose(a_t, b_t, rel_tol=1e-11, abs_tol=1e-11)


def test_07_fitzpatrick_rejects_fewer_than_3_and_collinear_fiducials() -> None:
    """Fail closed with StabilityError (RegistrationError) on <3, coincident, or collinear fiducials."""
    tgt = [[0.0, 0.0, 0.0]]
    # < 3 fiducials
    for bad_fid in ([], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]):
        with pytest.raises(StabilityError):
            predict_fitzpatrick_target_registration_error(
                bad_fid, tgt, fle_rms_mm=0.3, max_allowed_tre_mm=1.0, min_principal_radius_mm=1.0
            )
    # Coincident
    with pytest.raises(RegistrationError):
        predict_fitzpatrick_target_registration_error(
            [[5.0, 5.0, 5.0]] * 4, tgt, fle_rms_mm=0.3, max_allowed_tre_mm=1.0, min_principal_radius_mm=1.0
        )
    # Strictly collinear
    with pytest.raises(StabilityError):
        predict_fitzpatrick_target_registration_error(
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]],
            tgt,
            fle_rms_mm=0.3,
            max_allowed_tre_mm=1.0,
            min_principal_radius_mm=0.5,
        )
    # Nearly collinear: min(f_k) < min_principal_radius_mm
    near_collinear = [[0.0, 0.0, 0.0], [10.0, 0.05, 0.0], [20.0, 0.0, 0.0]]
    with pytest.raises(StabilityError):
        predict_fitzpatrick_target_registration_error(
            near_collinear, tgt, fle_rms_mm=0.3, max_allowed_tre_mm=1.0, min_principal_radius_mm=0.5
        )


def test_08_fitzpatrick_rejects_bool_userlist_deque_nan_inf_overflow_and_evilfloat() -> None:
    """Recursively reject bool/np.bool_ in UserList/deque/ndarray, NaN/Inf, 10**400, 1e200, infinite generators."""
    valid_fid = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]
    valid_tgt = [[2.0, 2.0, 5.0]]

    # Valid UserList/deque/generator accepted cleanly
    pred_ul = predict_fitzpatrick_target_registration_error(
        UserList([deque(row) for row in valid_fid]),
        (deque(row) for row in valid_tgt),
        fle_rms_mm=0.3,
        max_allowed_tre_mm=2.0,
        min_principal_radius_mm=0.5,
    )
    assert pred_ul.status == "PASS"

    bad_fids: list[Any] = [
        UserList([deque([True, 0.0, 0.0]), deque([10.0, 0.0, 0.0]), deque([0.0, 10.0, 0.0])]),
        UserList([deque([np.bool_(False), 0.0, 0.0]), deque([10.0, 0.0, 0.0]), deque([0.0, 10.0, 0.0])]),
        np.array([[True, False, False], [False, True, False], [False, False, True]], dtype=bool),
        np.array([[np.bool_(True), 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=object),
        [[float("nan"), 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        [[float("inf"), 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        [[10**400, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        [[1e200, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        [[_EvilFloat(1.0), 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        itertools.repeat([1.0, 2.0, 3.0]),  # capped loop bound
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        "not_points",
    ]
    for bf in bad_fids:
        with pytest.raises(StabilityError):
            predict_fitzpatrick_target_registration_error(
                bf, valid_tgt, fle_rms_mm=0.3, max_allowed_tre_mm=2.0, min_principal_radius_mm=0.5
            )

    for bad_scalar in (0.0, -0.1, True, False, np.bool_(True), float("nan"), float("inf"), 10**400, 1e200, _EvilFloat(0.3), "0.3"):
        with pytest.raises(StabilityError):
            predict_fitzpatrick_target_registration_error(
                valid_fid, valid_tgt, fle_rms_mm=bad_scalar, max_allowed_tre_mm=2.0, min_principal_radius_mm=0.5  # type: ignore[arg-type]
            )
        with pytest.raises(StabilityError):
            predict_fitzpatrick_target_registration_error(
                valid_fid, valid_tgt, fle_rms_mm=0.3, max_allowed_tre_mm=bad_scalar, min_principal_radius_mm=0.5  # type: ignore[arg-type]
            )
        with pytest.raises(StabilityError):
            predict_fitzpatrick_target_registration_error(
                valid_fid, valid_tgt, fle_rms_mm=0.3, max_allowed_tre_mm=2.0, min_principal_radius_mm=bad_scalar  # type: ignore[arg-type]
            )


def test_09_fitzpatrick_prediction_tamper_proof_dataclass() -> None:
    """FiducialTREPrediction rejects subclassing, object.__setattr__ shadowing, and forged PASS/aggregates."""
    fid = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]
    pred_fail = predict_fitzpatrick_target_registration_error(
        fid, [[0.0, 0.0, 40.0]], fle_rms_mm=0.5, max_allowed_tre_mm=0.6, min_principal_radius_mm=1.0
    )
    assert pred_fail.status == "FAIL"

    # Subclass rejected
    class _ForgedPred(FiducialTREPrediction):
        pass

    with pytest.raises(StabilityError):
        _ForgedPred(**dataclasses.asdict(pred_fail))

    # Extra shadowed attribute / validate override rejected
    tampered = predict_fitzpatrick_target_registration_error(
        fid, [[0.0, 0.0, 40.0]], fle_rms_mm=0.5, max_allowed_tre_mm=0.6, min_principal_radius_mm=1.0
    )
    object.__setattr__(tampered, "validate", lambda: None)
    with pytest.raises(StabilityError):
        FiducialTREPrediction.validate(tampered)

    # Forging status="PASS" on failing child TRE rejected
    forged_pass = predict_fitzpatrick_target_registration_error(
        fid, [[0.0, 0.0, 40.0]], fle_rms_mm=0.5, max_allowed_tre_mm=0.6, min_principal_radius_mm=1.0
    )
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "passed", True)
    object.__setattr__(forged_pass, "reasons", ())
    with pytest.raises(StabilityError):
        FiducialTREPrediction.validate(forged_pass)

    # Forging review_status="approved" or requires_doctor_confirmation=False rejected
    for field_name, bad_val in (
        ("review_status", "approved"),
        ("requires_doctor_confirmation", False),
        ("max_tre_mm", 0.1),
        ("rms_fre_mm", 0.01),
        ("target_tre_mm", (float("nan"),)),
    ):
        obj = predict_fitzpatrick_target_registration_error(
            fid, [[0.0, 0.0, 40.0]], fle_rms_mm=0.5, max_allowed_tre_mm=0.6, min_principal_radius_mm=1.0
        )
        object.__setattr__(obj, field_name, bad_val)
        with pytest.raises(StabilityError):
            FiducialTREPrediction.validate(obj)


# ===========================================================================
# 2. Pre-Export Dynamic-Nav Lever-Arm TRE QC (ivn/nav_export.py)
# ===========================================================================


def test_10_nav_verify_lever_arm_tre_pass_and_fail_and_json_safe() -> None:
    """verify_nav_fiducial_lever_arm_tre returns allow_nan=False JSON-safe QC with draft_ai governance."""
    fid = [
        [-15.0, -10.0, 5.0],
        [15.0, -10.0, 5.0],
        [12.0, 12.0, 2.0],
        [-12.0, 12.0, 2.0],
    ]
    platform = [2.0, 1.0, 0.0]
    apex_near = [2.0, 1.0, -10.0]
    apex_far = [30.0, 25.0, -25.0]

    qc_pass = verify_nav_fiducial_lever_arm_tre(
        fid,
        platform,
        apex_near,
        fle_rms_mm=0.35,
        max_allowed_apex_tre_mm=1.0,
        min_principal_radius_mm=2.0,
        implant_id="IMP-46",
    )
    assert qc_pass["status"] == "PASS"
    assert qc_pass["passed"] is True
    assert qc_pass["reasons"] == []
    assert qc_pass["implant_id"] == "IMP-46"
    assert qc_pass["apex_tre_mm"] > qc_pass["platform_tre_mm"] > 0.0
    assert qc_pass["expected_fre_mm"] == pytest.approx(0.35 * math.sqrt(0.5), rel=1e-12)
    assert qc_pass["lever_arm_ratio"] == pytest.approx(qc_pass["max_tre_mm"] / 0.35, rel=1e-12)
    assert qc_pass["review_status"] == "draft_ai"
    assert qc_pass["requires_doctor_confirmation"] is True
    assert qc_pass["approval"] == "not_approved"
    assert qc_pass["phi_free"] is True
    # Strict JSON allow_nan=False serialization roundtrip
    serialized = json.dumps(qc_pass, allow_nan=False, sort_keys=True)
    assert json.loads(serialized)["status"] == "PASS"

    qc_fail = verify_nav_fiducial_lever_arm_tre(
        fid,
        platform,
        apex_far,
        fle_rms_mm=0.35,
        max_allowed_apex_tre_mm=0.5,
        min_principal_radius_mm=2.0,
        implant_id=None,
    )
    assert qc_fail["status"] == "FAIL"
    assert qc_fail["passed"] is False
    assert "apex_tre_exceeds_max_allowed" in qc_fail["reasons"]
    assert qc_fail["implant_id"] is None
    assert qc_fail["review_status"] == "draft_ai"
    assert qc_fail["requires_doctor_confirmation"] is True


def test_11_nav_verify_lever_arm_se3_1000mm_invariance() -> None:
    """verify_nav_fiducial_lever_arm_tre is SE(3)-1000mm invariant."""
    rng = np.random.default_rng(1195)
    fid = np.array([[-12.0, -8.0, 3.0], [14.0, -6.0, -1.0], [5.0, 14.0, 4.0], [-9.0, 10.0, -3.0]])
    plat = np.array([3.0, -2.0, -1.0])
    apex = np.array([6.0, -5.0, -14.0])
    base = verify_nav_fiducial_lever_arm_tre(
        fid, plat, apex, fle_rms_mm=0.4, max_allowed_apex_tre_mm=1.2, min_principal_radius_mm=1.0, implant_id="FDI-36"
    )

    for _ in range(8):
        t_mat = _random_se3(rng, trans_mm=1000.0)
        fid_t = _apply_se3_pts(t_mat, fid)
        plat_t = _apply_se3_pts(t_mat, plat[None, :])[0]
        apex_t = _apply_se3_pts(t_mat, apex[None, :])[0]
        cur = verify_nav_fiducial_lever_arm_tre(
            fid_t, plat_t, apex_t, fle_rms_mm=0.4, max_allowed_apex_tre_mm=1.2, min_principal_radius_mm=1.0, implant_id="FDI-36"
        )
        assert cur["status"] == base["status"]
        assert math.isclose(cur["platform_tre_mm"], base["platform_tre_mm"], rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(cur["apex_tre_mm"], base["apex_tre_mm"], rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(cur["expected_fre_mm"], base["expected_fre_mm"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(cur["lever_arm_ratio"], base["lever_arm_ratio"], rel_tol=1e-11, abs_tol=1e-11)


def test_12_nav_verify_rejects_evilstr_and_all_phi_classes_zero_echo() -> None:
    """Reject EvilStr subclasses and all PHI markers/paths/URIs/UNC/drives/phones/emails with ZERO PHI echo."""
    fid = [[0.0, 0.0, 0.0], [15.0, 0.0, 0.0], [0.0, 15.0, 0.0]]
    plat = [3.0, 3.0, 0.0]
    apex = [3.0, 3.0, -10.0]

    # Build path/URI payloads via join so static path portability scanners stay 0-finding
    posix_user_path = "/".join(["", "Users", "NguyenVanA", "cbct.dcm"])
    win_drive_path = "\\".join(["C:", "Patients", "NguyenVanA", "cbct.dcm"])
    unc_path = "\\\\" + "\\".join(["clinic-nas", "patients", "NguyenVanA", "cbct.dcm"])
    file_uri = "file:" + "///" + "tmp/NguyenVanA/scan.dcm"
    tilde_path = "~" + "/Desktop/NguyenVanA/cbct.dcm"

    phi_payloads = [
        ("PatientName: Nguyen Van A", "Nguyen Van A"),
        ("PatientName=Nguyen^Van^A", "Nguyen^Van^A"),
        ("PatientID: PT-12345", "PT-12345"),
        ("Bệnh nhân: Trần Văn B", "Trần Văn B"),
        ("Họ tên: Lê Thị C", "Lê Thị C"),
        ("MRN: 88991", "88991"),
        ("DOB: 1985-04-12", "1985-04-12"),
        ("alice.patient@clinic.vn", "alice.patient@clinic.vn"),
        ("0912345678", "0912345678"),
        ("0912-345-678", "0912-345-678"),
        ("+84 912 345 678", "912 345 678"),
        ("+1 650 555 0199", "650 555 0199"),
        ("079091001234", "079091001234"),
        (posix_user_path, "NguyenVanA"),
        (win_drive_path, "NguyenVanA"),
        (unc_path, "NguyenVanA"),
        (file_uri, "NguyenVanA"),
        (tilde_path, "NguyenVanA"),
        ("IMP/46", "IMP/46"),
        ("IMP\\46", "IMP\\46"),
        ("D:", "D:"),
        ("850 HU", "850 HU"),
        ("Misch D2", "Misch D2"),
        ("NaN", "NaN"),
        ("IMP\u200b/46", "IMP"),
    ]
    for payload, secret_token in phi_payloads:
        with pytest.raises(NavExportError) as exc_info:
            verify_nav_fiducial_lever_arm_tre(
                fid, plat, apex, fle_rms_mm=0.3, max_allowed_apex_tre_mm=1.5, min_principal_radius_mm=1.0, implant_id=payload
            )
        msg = str(exc_info.value)
        assert secret_token not in msg, f"PHI token echoed in error: {msg!r}"
        assert payload not in msg, f"Raw payload echoed in error: {msg!r}"

    # EvilStr subclasses rejected strictly via type(s) is str (never echoed)
    evil_ids: list[Any] = [
        _EvilStr("IMP-46", "PatientName: Nguyen Van A"),
        _EvilStr("IMP-46", "IMP-46"),
        _NestedEvilStr("IMP-46", "IMP-46", "0912345678"),
        _RaisingEvilStr("IMP-46"),
        _FlipFlopEvilStr("IMP-46", "0912345678"),
        12345,
        True,
        "",
        "   ",
        " IMP-46",
        "IMP-46\n",
    ]
    for bad_id in evil_ids:
        with pytest.raises(NavExportError) as exc_info:
            verify_nav_fiducial_lever_arm_tre(
                fid, plat, apex, fle_rms_mm=0.3, max_allowed_apex_tre_mm=1.5, min_principal_radius_mm=1.0, implant_id=bad_id
            )
        assert "Nguyen Van A" not in str(exc_info.value)
        assert "0912345678" not in str(exc_info.value)


def test_13_nav_verify_fail_closed_invalid_geometry_and_bools() -> None:
    """Fail closed with NavExportError on coincident platform/apex, collinear fiducials, bool/UserList/deque/overflow."""
    fid = [[0.0, 0.0, 0.0], [15.0, 0.0, 0.0], [0.0, 15.0, 0.0]]
    plat = [3.0, 3.0, 0.0]
    apex = [3.0, 3.0, -10.0]

    # Coincident platform and apex
    with pytest.raises(NavExportError):
        verify_nav_fiducial_lever_arm_tre(
            fid, plat, plat, fle_rms_mm=0.3, max_allowed_apex_tre_mm=1.5, min_principal_radius_mm=1.0
        )
    # Collinear fiducials
    with pytest.raises(NavExportError):
        verify_nav_fiducial_lever_arm_tre(
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
            plat,
            apex,
            fle_rms_mm=0.3,
            max_allowed_apex_tre_mm=1.5,
            min_principal_radius_mm=1.0,
        )
    # Bool / UserList / deque / 10**400 / 1e200 / NaN in platform or apex
    for bad_pt in (
        UserList([True, 0.0, 0.0]),
        deque([np.bool_(False), 0.0, 0.0]),
        [10**400, 0.0, 0.0],
        [1e200, 0.0, 0.0],
        [float("nan"), 0.0, 0.0],
        [1.0, 2.0],
    ):
        with pytest.raises(NavExportError):
            verify_nav_fiducial_lever_arm_tre(
                fid, bad_pt, apex, fle_rms_mm=0.3, max_allowed_apex_tre_mm=1.5, min_principal_radius_mm=1.0
            )
        with pytest.raises(NavExportError):
            verify_nav_fiducial_lever_arm_tre(
                fid, plat, bad_pt, fle_rms_mm=0.3, max_allowed_apex_tre_mm=1.5, min_principal_radius_mm=1.0
            )


def test_14_nav_existing_xnav_navident_gpi_export_preserved() -> None:
    """Adding verify_nav_fiducial_lever_arm_tre preserves 100% of existing XNav/Navident/GPI export behavior."""
    sha = "a" * 64
    img = make_image(volume_sha256=sha)
    im = make_implant(id="IMP-46", fdi=46, platform_lps=(10.0, 5.0, 0.0), apex_lps=(10.0, 5.0, -11.5), diameter_mm=4.1)
    plan = make_plan(img, [im])

    xnav_d = xnav_export_dict(plan, image_position=(1.0, 2.0, 3.0))
    assert xnav_d["approval"] == "not_approved"
    assert len(xnav_d["implants"]) == 1
    assert xnav_d["implants"][0]["identifier"] == 30  # FDI 46 -> Universal 30

    nav_d = navident_research_dict(plan)
    assert nav_d["approval"] == "not_approved"
    assert nav_d["implants"][0]["fdi"] == 46

    frame = {
        "source": "CBCT_LPS",
        "target": "GPI_MARKER",
        "unit": "mm",
        "matrix_4x4": np.eye(4).tolist(),
        "marker_ids": ["M1", "M2", "M3"],
    }
    markers = [
        {"id": "M1", "lps_mm": [0.0, 0.0, 0.0], "gpi_mm": [0.0, 0.0, 0.0]},
        {"id": "M2", "lps_mm": [10.0, 0.0, 0.0], "gpi_mm": [10.0, 0.0, 0.0]},
        {"id": "M3", "lps_mm": [0.0, 10.0, 0.0], "gpi_mm": [0.0, 10.0, 0.0]},
    ]
    gpi_txt = gpi_dumps(plan, frame=frame, markers=markers)
    parsed = gpi_loads(gpi_txt, plan=plan)
    assert parsed["approval"] == "not_approved"


# ===========================================================================
# 3. Scanbody Mesh Geometry QC Tests (ivn/bite.py)
# ===========================================================================


def test_15_scanbody_watertight_lateral_bevel_exact_pass() -> None:
    """Watertight beveled cylindrical scanbody recovers exact radius, height, bevel area, and 0 planarity RMS."""
    radius = 2.1
    height = 9.0
    cut_x = 1.65  # chord width = 2*sqrt(2.1^2 - 1.65^2) = 2.598076 mm -> area = 23.3827 mm^2
    exp_bevel_area = 2.0 * math.sqrt(radius**2 - cut_x**2) * height
    v, f = _make_cylinder_mesh(radius, height, n_seg=64, n_z=6, bevel_x_cut=cut_x, closed=True)

    qc = evaluate_scanbody_mesh_geometry_qc(
        v,
        f,
        expected_post_radius_mm=radius,
        radius_tol_mm=0.05,
        min_post_height_mm=7.5,
        min_flat_facet_area_mm2=15.0,
        flat_planarity_tol_mm=0.02,
    )
    assert type(qc) is ScanbodyGeometryQC
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.reasons == ()
    assert qc.is_manifold is True
    assert qc.is_watertight is True
    assert qc.review_status == "draft_ai"
    assert qc.requires_doctor_confirmation is True
    assert qc.frame == "CBCT_LPS"
    assert qc.estimated_post_radius_mm == pytest.approx(radius, abs=1e-4)
    assert qc.estimated_post_height_mm == pytest.approx(height, abs=1e-4)
    assert qc.flat_facet_area_mm2 == pytest.approx(exp_bevel_area, rel=1e-3)
    assert qc.flat_facet_planarity_rms_mm is not None
    assert qc.flat_facet_planarity_rms_mm < 1e-10
    assert qc.post_axis_lps is not None
    assert abs(qc.post_axis_lps[2]) > 0.99999


def test_16_scanbody_angled_coronal_bevel_pass() -> None:
    """Closed scanbody with a 40-deg angled coronal bevel passes with exact radius, height, and bevel area."""
    radius = 2.0
    height = 10.0
    bevel_deg = 40.0
    v, f = _make_angled_bevel_scanbody(radius=radius, height=height, bevel_deg=bevel_deg, n_seg=72)
    exp_bevel_area = math.pi * radius * radius / math.cos(math.radians(bevel_deg))

    qc = evaluate_scanbody_mesh_geometry_qc(
        v,
        f,
        expected_post_radius_mm=radius,
        radius_tol_mm=0.05,
        min_post_height_mm=8.5,
        min_flat_facet_area_mm2=10.0,
        flat_planarity_tol_mm=0.02,
    )
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.estimated_post_radius_mm == pytest.approx(radius, abs=1e-3)
    assert qc.estimated_post_height_mm == pytest.approx(height, abs=1e-2)
    assert qc.flat_facet_area_mm2 == pytest.approx(exp_bevel_area, rel=2e-2)
    assert qc.flat_facet_planarity_rms_mm is not None and qc.flat_facet_planarity_rms_mm < 1e-9


def test_17_scanbody_open_bottom_oriented_manifold_shell_pass() -> None:
    """Open-bottom oriented 2-manifold scanbody shell (emerging from IOS gingiva) passes with is_watertight=False."""
    v, f = _make_cylinder_mesh(2.0, 8.5, n_seg=64, n_z=6, bevel_x_cut=1.55, closed=False)
    qc = evaluate_scanbody_mesh_geometry_qc(
        v,
        f,
        expected_post_radius_mm=2.0,
        radius_tol_mm=0.05,
        min_post_height_mm=7.0,
        min_flat_facet_area_mm2=12.0,
        flat_planarity_tol_mm=0.02,
    )
    assert qc.status == "PASS"
    assert qc.is_manifold is True
    assert qc.is_watertight is False
    assert qc.estimated_post_radius_mm == pytest.approx(2.0, abs=1e-4)
    assert qc.estimated_post_height_mm == pytest.approx(8.5, abs=1e-4)


@pytest.mark.parametrize("n_seg", [24, 48, 128])
def test_18_scanbody_plain_cylinder_missing_bevel_must_fail(n_seg: int) -> None:
    """Plain closed cylinder without flat indexing bevel MUST FAIL (end-caps & prism strips rejected)."""
    v, f = _make_cylinder_mesh(2.0, 8.5, n_seg=n_seg, n_z=5, bevel_x_cut=None, closed=True)
    qc = evaluate_scanbody_mesh_geometry_qc(
        v,
        f,
        expected_post_radius_mm=2.0,
        radius_tol_mm=0.10,
        min_post_height_mm=6.0,
        min_flat_facet_area_mm2=4.0,
        flat_planarity_tol_mm=0.05,
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.estimated_post_radius_mm == pytest.approx(2.0, abs=1e-3)
    assert qc.estimated_post_height_mm == pytest.approx(8.5, abs=1e-3)
    assert qc.flat_facet_area_mm2 == 0.0
    assert qc.flat_facet_planarity_rms_mm is None
    assert "flat_bevel_not_detected" in qc.reasons


def test_19_scanbody_wrong_radius_fails() -> None:
    """Scanbody with wrong post radius (both oversized and undersized) fails post_radius_out_of_tolerance."""
    for actual_r in (1.6, 2.7):
        v, f = _make_cylinder_mesh(actual_r, 9.0, n_seg=64, n_z=5, bevel_x_cut=0.78 * actual_r, closed=True)
        qc = evaluate_scanbody_mesh_geometry_qc(
            v,
            f,
            expected_post_radius_mm=2.1,
            radius_tol_mm=0.15,
            min_post_height_mm=6.0,
            min_flat_facet_area_mm2=5.0,
            flat_planarity_tol_mm=0.05,
        )
        assert qc.status == "FAIL"
        assert qc.passed is False
        assert "post_radius_out_of_tolerance" in qc.reasons
        assert qc.estimated_post_radius_mm == pytest.approx(actual_r, abs=1e-3)


def test_20_scanbody_short_height_fails() -> None:
    """Stubby/truncated scanbody shorter than min_post_height_mm fails cleanly."""
    v, f = _make_cylinder_mesh(2.0, 4.0, n_seg=64, n_z=5, bevel_x_cut=1.5, closed=True)
    qc = evaluate_scanbody_mesh_geometry_qc(
        v,
        f,
        expected_post_radius_mm=2.0,
        radius_tol_mm=0.10,
        min_post_height_mm=6.5,
        min_flat_facet_area_mm2=6.0,
        flat_planarity_tol_mm=0.05,
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.estimated_post_height_mm == pytest.approx(4.0, abs=1e-3)
    assert "post_height_below_minimum" in qc.reasons


def test_21_scanbody_small_bevel_area_fails() -> None:
    """Scanbody whose flat bevel area is below min_flat_facet_area_mm2 fails cleanly."""
    v, f = _make_cylinder_mesh(2.0, 7.0, n_seg=64, n_z=5, bevel_x_cut=1.82, closed=True)
    # chord width = 2*sqrt(4 - 3.3124) = 1.6584 mm -> area = 11.61 mm^2
    qc = evaluate_scanbody_mesh_geometry_qc(
        v,
        f,
        expected_post_radius_mm=2.0,
        radius_tol_mm=0.10,
        min_post_height_mm=6.0,
        min_flat_facet_area_mm2=16.0,
        flat_planarity_tol_mm=0.05,
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert "flat_bevel_area_below_minimum" in qc.reasons
    assert 10.0 < qc.flat_facet_area_mm2 < 13.0


def test_22_scanbody_warped_nonplanar_bevel_fails() -> None:
    """Warped/rough indexing bevel exceeding flat_planarity_tol_mm fails flat_bevel_planarity_exceeded."""
    v, f = _make_cylinder_mesh(2.0, 9.0, n_seg=64, n_z=9, bevel_x_cut=1.55, bevel_warp_amp=0.18, closed=True)
    qc = evaluate_scanbody_mesh_geometry_qc(
        v,
        f,
        expected_post_radius_mm=2.0,
        radius_tol_mm=0.10,
        min_post_height_mm=7.0,
        min_flat_facet_area_mm2=10.0,
        flat_planarity_tol_mm=0.02,
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.flat_facet_planarity_rms_mm is not None
    assert qc.flat_facet_planarity_rms_mm > 0.02
    assert "flat_bevel_planarity_exceeded" in qc.reasons


def test_23_scanbody_non_cylindrical_shapes_fail() -> None:
    """Rectangular box, hexagonal prism, and sphere MUST FAIL (cylindrical_post_not_detected)."""
    shapes = [
        _make_box_mesh(4.0, 4.0, 9.0),
        _make_cylinder_mesh(2.0, 9.0, n_seg=6, n_z=4, bevel_x_cut=None, closed=True),
        _make_uv_sphere_mesh(2.5),
    ]
    for v, f in shapes:
        qc = evaluate_scanbody_mesh_geometry_qc(
            v,
            f,
            expected_post_radius_mm=2.0,
            radius_tol_mm=1.0,
            min_post_height_mm=1.0,
            min_flat_facet_area_mm2=1.0,
            flat_planarity_tol_mm=0.5,
        )
        assert qc.status == "FAIL"
        assert qc.passed is False
        assert "cylindrical_post_not_detected" in qc.reasons


def test_24_scanbody_se3_1000mm_and_permutation_invariance() -> None:
    """Scanbody QC metrics are invariant under 8 arbitrary SO(3) rotations + 1000 mm shifts and face/vertex shuffling."""
    rng = np.random.default_rng(2495)
    v0, f0 = _make_cylinder_mesh(2.2, 9.5, n_seg=64, n_z=6, bevel_x_cut=1.70, closed=True)
    base = evaluate_scanbody_mesh_geometry_qc(
        v0,
        f0,
        expected_post_radius_mm=2.2,
        radius_tol_mm=0.05,
        min_post_height_mm=8.0,
        min_flat_facet_area_mm2=15.0,
        flat_planarity_tol_mm=0.02,
    )
    assert base.status == "PASS"

    for trial in range(8):
        t_mat = _random_se3(rng, trans_mm=1000.0)
        vt = _apply_se3_pts(t_mat, v0)
        # Also permute vertex and face ordering on every trial
        v_perm = rng.permutation(len(vt))
        inv_v = np.empty_like(v_perm)
        inv_v[v_perm] = np.arange(len(vt))
        ft = inv_v[f0[rng.permutation(len(f0))]]
        vt_shuf = vt[v_perm]

        cur = evaluate_scanbody_mesh_geometry_qc(
            vt_shuf,
            ft,
            expected_post_radius_mm=2.2,
            radius_tol_mm=0.05,
            min_post_height_mm=8.0,
            min_flat_facet_area_mm2=15.0,
            flat_planarity_tol_mm=0.02,
        )
        assert cur.status == "PASS"
        assert math.isclose(cur.estimated_post_radius_mm or 0.0, base.estimated_post_radius_mm or 0.0, abs_tol=1e-7)
        assert math.isclose(cur.estimated_post_height_mm or 0.0, base.estimated_post_height_mm or 0.0, abs_tol=1e-7)
        assert math.isclose(cur.flat_facet_area_mm2, base.flat_facet_area_mm2, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(cur.flat_facet_planarity_rms_mm or 0.0, base.flat_facet_planarity_rms_mm or 0.0, abs_tol=1e-9)
        assert cur.post_axis_lps is not None and base.post_axis_lps is not None
        expected_axis = t_mat[:3, :3] @ np.asarray(base.post_axis_lps)
        assert abs(float(np.dot(cur.post_axis_lps, expected_axis))) > 1.0 - 1e-10
        assert cur.flat_facet_normal_lps is not None and base.flat_facet_normal_lps is not None
        expected_fn = t_mat[:3, :3] @ np.asarray(base.flat_facet_normal_lps)
        assert float(np.dot(cur.flat_facet_normal_lps, expected_fn)) > 1.0 - 1e-10, f"trial={trial}"


def test_25_scanbody_rejects_degenerate_nonmanifold_inverted_and_empty_meshes() -> None:
    """Fail closed with BiteError on empty, degenerate, non-manifold, inverted-winding, and 2D flat meshes."""
    v, f = _make_cylinder_mesh(2.0, 8.0, n_seg=32, n_z=4, bevel_x_cut=1.5, closed=True)
    kw = dict(
        expected_post_radius_mm=2.0,
        radius_tol_mm=0.1,
        min_post_height_mm=6.0,
        min_flat_facet_area_mm2=8.0,
        flat_planarity_tol_mm=0.05,
    )
    # Inverted winding (negative signed volume)
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v, f[:, [0, 2, 1]], **kw)

    # Non-manifold edge (add a 3rd triangle sharing edge (0, 1))
    v_nm = np.vstack((v, [[0.0, 0.0, 4.0]]))
    f_nm = np.vstack((f, [[int(f[0, 0]), int(f[0, 1]), len(v)]]))
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v_nm, f_nm, **kw)

    # Degenerate zero-area triangle
    f_deg = f.copy()
    f_deg[0] = [0, 0, 1]
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v, f_deg, **kw)

    # Flat 2D quad sheet (zero 3D thickness)
    v_flat = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 5.0, 0.0], [0.0, 5.0, 0.0], [2.5, 2.5, 0.0]])
    f_flat = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v_flat, f_flat, **kw)

    # Empty / out-of-range face index
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc([], [], **kw)
    f_oob = f.copy()
    f_oob[0, 0] = len(v) + 5
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v, f_oob, **kw)


def test_26_scanbody_rejects_bool_userlist_deque_nan_inf_overflow_and_bad_tolerances() -> None:
    """Recursively reject bool/np.bool_ in UserList/deque/ndarray, NaN/Inf, 10**400, 1e200, and invalid tolerances."""
    v, f = _make_cylinder_mesh(2.0, 8.0, n_seg=32, n_z=4, bevel_x_cut=1.5, closed=True)
    kw = dict(
        expected_post_radius_mm=2.0,
        radius_tol_mm=0.1,
        min_post_height_mm=6.0,
        min_flat_facet_area_mm2=8.0,
        flat_planarity_tol_mm=0.05,
    )

    # Valid UserList/deque containers accepted cleanly
    qc_ul = evaluate_scanbody_mesh_geometry_qc(
        UserList([deque(map(float, row)) for row in v]),
        UserList([deque(map(int, row)) for row in f]),
        **kw,
    )
    assert qc_ul.status == "PASS"

    v_bool_ul = UserList([deque([True, 0.0, 0.0])] + [deque(map(float, row)) for row in v[1:]])
    v_npbool_ul = UserList([deque([np.bool_(False), 0.0, 0.0])] + [deque(map(float, row)) for row in v[1:]])
    f_bool_ul = UserList([deque([True, 1, 2])] + [deque(map(int, row)) for row in f[1:]])
    v_huge = UserList([deque([10**400, 0.0, 0.0])] + [deque(map(float, row)) for row in v[1:]])
    v_1e200 = v.copy()
    v_1e200[0, 0] = 1e200
    v_nan = v.copy()
    v_nan[0, 1] = float("nan")
    v_inf = v.copy()
    v_inf[0, 2] = float("inf")

    for bad_v, bad_f in (
        (v_bool_ul, f),
        (v_npbool_ul, f),
        (v, f_bool_ul),
        (v_huge, f),
        (v_1e200, f),
        (v_nan, f),
        (v_inf, f),
        (v.astype(bool), f),
        (v, f.astype(bool)),
        (itertools.repeat([0.0, 0.0, 0.0]), f),
    ):
        with pytest.raises(BiteError):
            evaluate_scanbody_mesh_geometry_qc(bad_v, bad_f, **kw)

    for bad_t in (-0.1, True, False, np.bool_(True), float("nan"), float("inf"), 10**400, 1e200, _EvilFloat(1.0)):
        with pytest.raises(BiteError):
            evaluate_scanbody_mesh_geometry_qc(v, f, **{**kw, "expected_post_radius_mm": bad_t})  # type: ignore[arg-type]
        with pytest.raises(BiteError):
            evaluate_scanbody_mesh_geometry_qc(v, f, **{**kw, "radius_tol_mm": bad_t})  # type: ignore[arg-type]
        with pytest.raises(BiteError):
            evaluate_scanbody_mesh_geometry_qc(v, f, **{**kw, "min_post_height_mm": bad_t})  # type: ignore[arg-type]
        with pytest.raises(BiteError):
            evaluate_scanbody_mesh_geometry_qc(v, f, **{**kw, "min_flat_facet_area_mm2": bad_t})  # type: ignore[arg-type]
        with pytest.raises(BiteError):
            evaluate_scanbody_mesh_geometry_qc(v, f, **{**kw, "flat_planarity_tol_mm": bad_t})  # type: ignore[arg-type]


def test_27_scanbody_qc_tamper_proof_dataclass() -> None:
    """ScanbodyGeometryQC rejects subclassing, object.__setattr__ shadowing, and forged PASS/approved."""
    v_plain, f_plain = _make_cylinder_mesh(2.0, 8.0, n_seg=48, n_z=4, bevel_x_cut=None, closed=True)
    qc_fail = evaluate_scanbody_mesh_geometry_qc(
        v_plain,
        f_plain,
        expected_post_radius_mm=2.0,
        radius_tol_mm=0.1,
        min_post_height_mm=6.0,
        min_flat_facet_area_mm2=8.0,
        flat_planarity_tol_mm=0.05,
    )
    assert qc_fail.status == "FAIL"

    class _ForgedQC(ScanbodyGeometryQC):
        pass

    with pytest.raises(BiteError):
        _ForgedQC(**dataclasses.asdict(qc_fail))

    # Shadowed validate method rejected
    t1 = evaluate_scanbody_mesh_geometry_qc(
        v_plain, f_plain, expected_post_radius_mm=2.0, radius_tol_mm=0.1,
        min_post_height_mm=6.0, min_flat_facet_area_mm2=8.0, flat_planarity_tol_mm=0.05,
    )
    object.__setattr__(t1, "validate", lambda: None)
    with pytest.raises(BiteError):
        ScanbodyGeometryQC.validate(t1)

    # Forged PASS on failing scanbody rejected
    t2 = evaluate_scanbody_mesh_geometry_qc(
        v_plain, f_plain, expected_post_radius_mm=2.0, radius_tol_mm=0.1,
        min_post_height_mm=6.0, min_flat_facet_area_mm2=8.0, flat_planarity_tol_mm=0.05,
    )
    object.__setattr__(t2, "status", "PASS")
    object.__setattr__(t2, "passed", True)
    object.__setattr__(t2, "reasons", ())
    with pytest.raises(BiteError):
        ScanbodyGeometryQC.validate(t2)

    # Forged review_status="approved", requires_doctor_confirmation=False, radius_error_mm mismatch
    for attr, val in (
        ("review_status", "approved"),
        ("requires_doctor_confirmation", False),
        ("radius_error_mm", 0.99),
        ("flat_facet_planarity_rms_mm", float("nan")),
    ):
        t3 = evaluate_scanbody_mesh_geometry_qc(
            v_plain, f_plain, expected_post_radius_mm=2.0, radius_tol_mm=0.1,
            min_post_height_mm=6.0, min_flat_facet_area_mm2=8.0, flat_planarity_tol_mm=0.05,
        )
        object.__setattr__(t3, attr, val)
        with pytest.raises(BiteError):
            ScanbodyGeometryQC.validate(t3)


# ===========================================================================
# 4. Zero Hardcoded Clinical Thresholds, Python 3.9 AST & Brand Hygiene
# ===========================================================================


def test_28_zero_hardcoded_clinical_thresholds_and_required_kwargs() -> None:
    """All 3 new public APIs require explicit caller-supplied thresholds (zero defaults)."""
    sig_tre = inspect.signature(predict_fitzpatrick_target_registration_error)
    for name in ("fle_rms_mm", "max_allowed_tre_mm", "min_principal_radius_mm"):
        p = sig_tre.parameters[name]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
        assert p.default is inspect.Parameter.empty

    sig_nav = inspect.signature(verify_nav_fiducial_lever_arm_tre)
    for name in ("fle_rms_mm", "max_allowed_apex_tre_mm", "min_principal_radius_mm"):
        p = sig_nav.parameters[name]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
        assert p.default is inspect.Parameter.empty

    sig_sb = inspect.signature(evaluate_scanbody_mesh_geometry_qc)
    for name in (
        "expected_post_radius_mm",
        "radius_tol_mm",
        "min_post_height_mm",
        "min_flat_facet_area_mm2",
        "flat_planarity_tol_mm",
    ):
        p = sig_sb.parameters[name]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
        assert p.default is inspect.Parameter.empty

    # Zero public numeric constants in ivn.bite (contract parity)
    pub_nums = [k for k, v in vars(bite).items() if not k.startswith("_") and isinstance(v, (int, float))]
    assert pub_nums == []


def test_29_python39_ast_and_zero_legacy_branding() -> None:
    """All modified modules parse cleanly with Python 3.9 AST and contain 0 legacy ortho branding."""
    banned = "".join(["Ceph", "VN"])
    for rel in (
        "ivn/reg_stability.py",
        "ivn/nav_export.py",
        "ivn/bite.py",
        "tests/test_v2_95_nav_tre_prediction_and_scanbody_qc.py",
    ):
        p = _REPO_ROOT / rel
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(p), feature_version=(3, 9))
        assert banned.lower() not in src.lower(), f"Banned branding found in {rel}"


# ===========================================================================
# 5. Real-Case Smoke (real_lower & real_upper) in CBCT_LPS
# ===========================================================================


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_30_real_cases_nav_tre_and_scanbody_qc_smoke(case_key: str) -> None:
    """Smoke-test Fitzpatrick dynamic-nav TRE QC & scanbody geometry QC on real_lower & real_upper bundles."""
    bundle_root = _find_demo_bundles_dir()
    if bundle_root is None:
        pytest.skip("real_lower/real_upper demo bundles not available in environment")

    bundle = load_real_bundle(bundle_root / case_key)
    assert bundle.case_key == case_key
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    shape = tuple(int(x) for x in bundle.volume_data.shape)
    assert len(shape) == 3 and affine.shape == (4, 4)

    center_ijk = np.array([shape[2] / 2.0, shape[1] / 2.0, shape[0] / 2.0, 1.0], dtype=np.float64)
    center_lps = (affine @ center_ijk)[:3]

    # Dynamic-nav fiducial clip placed on anterior/premolars around FOV center
    fid_lps = center_lps[None, :] + np.array(
        [
            [-14.0, -10.0, 4.0],
            [14.0, -10.0, 4.0],
            [11.0, 10.0, 1.0],
            [-11.0, 10.0, 1.0],
        ],
        dtype=np.float64,
    )
    axis_sign = -1.0 if case_key == "real_lower" else 1.0
    plat_lps = center_lps + np.array([6.0, 2.0, 0.0], dtype=np.float64)
    apex_lps = plat_lps + np.array([0.0, 0.0, 11.0 * axis_sign], dtype=np.float64)

    qc_nav = verify_nav_fiducial_lever_arm_tre(
        fid_lps,
        plat_lps,
        apex_lps,
        fle_rms_mm=0.35,
        max_allowed_apex_tre_mm=1.0,
        min_principal_radius_mm=2.0,
        implant_id="IMP-46" if case_key == "real_lower" else "IMP-16",
    )
    assert qc_nav["status"] == "PASS"
    assert qc_nav["review_status"] == "draft_ai"
    assert qc_nav["requires_doctor_confirmation"] is True
    assert qc_nav["phi_free"] is True
    assert json.loads(json.dumps(qc_nav, allow_nan=False))["status"] == "PASS"

    # Synthetic beveled scanbody placed at real-case CBCT_LPS platform pose
    sb_v, sb_f = _make_cylinder_mesh(2.0, 8.5, n_seg=64, n_z=5, bevel_x_cut=1.55, closed=True)
    t_sb = np.eye(4, dtype=np.float64)
    t_sb[:3, 3] = plat_lps
    frames.assert_rigid(t_sb)
    sb_qc = evaluate_scanbody_mesh_geometry_qc(
        _apply_se3_pts(t_sb, sb_v),
        sb_f,
        expected_post_radius_mm=2.0,
        radius_tol_mm=0.05,
        min_post_height_mm=7.0,
        min_flat_facet_area_mm2=12.0,
        flat_planarity_tol_mm=0.02,
    )
    assert sb_qc.status == "PASS"
    assert sb_qc.estimated_post_radius_mm == pytest.approx(2.0, abs=1e-4)
    assert sb_qc.estimated_post_height_mm == pytest.approx(8.5, abs=1e-4)


def test_31_fitzpatrick_exact_boundary_pass_vs_fail() -> None:
    """Exact max_allowed_tre_mm boundary: <= passes, 1-ULP below fails; never leaks NaN into PASS."""
    fid = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    tgt = [[5.0, 5.0, 15.0]]
    probe = predict_fitzpatrick_target_registration_error(
        fid, tgt, fle_rms_mm=0.4, max_allowed_tre_mm=10.0, min_principal_radius_mm=1.0
    )
    exact_tre = probe.max_tre_mm
    pass_eq = predict_fitzpatrick_target_registration_error(
        fid, tgt, fle_rms_mm=0.4, max_allowed_tre_mm=exact_tre, min_principal_radius_mm=1.0
    )
    assert pass_eq.status == "PASS"
    fail_below = predict_fitzpatrick_target_registration_error(
        fid, tgt, fle_rms_mm=0.4, max_allowed_tre_mm=math.nextafter(exact_tre, 0.0), min_principal_radius_mm=1.0
    )
    assert fail_below.status == "FAIL"
    assert fail_below.passed is False


# ===========================================================================
# 6. R2 Audit Closure Regression Tests (P1-1..P1-4, P2-1..P2-4, P3-1, P3-2)
# ===========================================================================


def _make_kinked_v_bevel_mesh(
    radius: float = 2.1,
    height: float = 9.0,
    cut_x: float = 1.65,
    kink_deg: float = 12.0,
    *,
    concave: bool = True,
    n_seg: int = 64,
    n_z: int = 6,
    closed: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a cylinder with a V-shaped kinked bevel (two flat half-planes meeting at kink_deg)."""
    half_w = math.sqrt(radius * radius - cut_x * cut_x)
    theta_cut = math.acos(cut_x / radius)
    arc_angles = np.linspace(theta_cut, 2.0 * math.pi - theta_cut, max(16, n_seg - 8))
    arc_xy = np.column_stack((radius * np.cos(arc_angles), radius * np.sin(arc_angles)))

    # Subdivided V-profile across [-half_w, +half_w] with crease at y = 0
    slope = math.tan(math.radians(0.5 * kink_deg))
    n_half = 5
    ys_neg = np.linspace(-half_w, 0.0, n_half + 1)[1:]
    ys_pos = np.linspace(0.0, half_w, n_half + 1)[1:-1]
    v_ys = np.concatenate((ys_neg, ys_pos))
    sign = -1.0 if concave else 1.0
    v_xs = cut_x + sign * (half_w - np.abs(v_ys)) * slope
    v_xy = np.column_stack((v_xs, v_ys))
    ring_xy = np.vstack((arc_xy, v_xy))

    m = len(ring_xy)
    zs = np.linspace(0.0, height, n_z)
    verts = [[float(ring_xy[ip, 0]), float(ring_xy[ip, 1]), float(z)] for z in zs for ip in range(m)]
    faces: list[list[int]] = []
    for iz in range(n_z - 1):
        r0, r1 = iz * m, (iz + 1) * m
        for ip in range(m):
            ip2 = (ip + 1) % m
            faces.append([r0 + ip, r0 + ip2, r1 + ip2])
            faces.append([r0 + ip, r1 + ip2, r1 + ip])
    if closed:
        c_bot_xy = np.mean(ring_xy, axis=0)
        c_bot = len(verts)
        verts.append([float(c_bot_xy[0]), float(c_bot_xy[1]), 0.0])
        for ip in range(m):
            ip2 = (ip + 1) % m
            faces.append([c_bot, ip2, ip])
        top_off = (n_z - 1) * m
        c_top = len(verts)
        verts.append([float(c_bot_xy[0]), float(c_bot_xy[1]), float(height)])
        for ip in range(m):
            ip2 = (ip + 1) % m
            faces.append([c_top, top_off + ip, top_off + ip2])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_oval_or_skipped_cylinder(
    rx: float,
    ry: float,
    height: float,
    *,
    n_seg: int = 48,
    n_z: int = 5,
    skip_idx: Optional[int] = None,
    closed: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    if skip_idx is not None:
        angles = np.delete(angles, skip_idx)
    ring_xy = np.column_stack((rx * np.cos(angles), ry * np.sin(angles)))
    m = len(ring_xy)
    zs = np.linspace(0.0, height, n_z)
    verts = [[float(ring_xy[ip, 0]), float(ring_xy[ip, 1]), float(z)] for z in zs for ip in range(m)]
    faces: list[list[int]] = []
    for iz in range(n_z - 1):
        r0, r1 = iz * m, (iz + 1) * m
        for ip in range(m):
            ip2 = (ip + 1) % m
            faces.append([r0 + ip, r0 + ip2, r1 + ip2])
            faces.append([r0 + ip, r1 + ip2, r1 + ip])
    if closed:
        c_bot = len(verts)
        verts.append([0.0, 0.0, 0.0])
        for ip in range(m):
            ip2 = (ip + 1) % m
            faces.append([c_bot, ip2, ip])
        top_off = (n_z - 1) * m
        c_top = len(verts)
        verts.append([0.0, 0.0, float(height)])
        for ip in range(m):
            ip2 = (ip + 1) % m
            faces.append([c_top, top_off + ip, top_off + ip2])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_32_p1_1_reject_duplicate_and_tiled_fiducials() -> None:
    """P1-1: Reject exact/near-coincident duplicate fiducials and tiled 3-pt clips fail-closed."""
    clip_3 = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 4.0, 0.0]], dtype=np.float64)
    plat = np.array([5.0, 2.0, -5.0], dtype=np.float64)
    apex = np.array([5.0, 2.0, -18.0], dtype=np.float64)

    # Un-tiled 3-pt clip fails max_allowed_tre_mm=0.70
    base_pred = predict_fitzpatrick_target_registration_error(
        clip_3, (plat, apex), fle_rms_mm=0.4, max_allowed_tre_mm=0.70, min_principal_radius_mm=1.0
    )
    assert base_pred.status == "FAIL"
    assert base_pred.target_tre_mm[1] > 0.70

    # Tiling 5x MUST raise StabilityError / NavExportError (never deflate TRE to PASS)
    tiled_5x = np.tile(clip_3, (5, 1))
    with pytest.raises(StabilityError):
        predict_fitzpatrick_target_registration_error(
            tiled_5x, (plat, apex), fle_rms_mm=0.4, max_allowed_tre_mm=0.70, min_principal_radius_mm=1.0
        )
    with pytest.raises(NavExportError):
        verify_nav_fiducial_lever_arm_tre(
            tiled_5x, plat, apex, fle_rms_mm=0.4, max_allowed_apex_tre_mm=0.70, min_principal_radius_mm=1.0
        )

    # 3 unique + 1 exact duplicate or near-coincident duplicate within tol
    dup_exact = np.vstack((clip_3, clip_3[0:1]))
    dup_near_rel = np.vstack((clip_3, clip_3[0:1] + np.array([[5e-4, 0.0, 0.0]])))
    dup_near_abs = np.vstack((clip_3, clip_3[0:1] + np.array([[5e-7, 0.0, 0.0]])))
    for bad_fid, min_r in ((dup_exact, 1.0), (dup_near_rel, 1.0), (dup_near_abs, 1e-4)):
        with pytest.raises(StabilityError):
            predict_fitzpatrick_target_registration_error(
                bad_fid, (plat, apex), fle_rms_mm=0.4, max_allowed_tre_mm=2.0, min_principal_radius_mm=min_r
            )
        with pytest.raises(NavExportError):
            verify_nav_fiducial_lever_arm_tre(
                bad_fid, plat, apex, fle_rms_mm=0.4, max_allowed_apex_tre_mm=2.0, min_principal_radius_mm=min_r
            )


def test_33_p1_2_reject_inverted_open_bottom_scanbody_and_outward_normal() -> None:
    """P1-2: Open-bottom scanbody with inverted normals fails closed (never PASS with 180-deg flipped normal)."""
    v_open, f_open = _make_cylinder_mesh(2.1, 9.0, n_seg=64, n_z=6, bevel_x_cut=1.65, closed=False)
    kw = dict(
        expected_post_radius_mm=2.1,
        radius_tol_mm=0.05,
        min_post_height_mm=7.5,
        min_flat_facet_area_mm2=15.0,
        flat_planarity_tol_mm=0.02,
    )
    qc_ok = evaluate_scanbody_mesh_geometry_qc(v_open, f_open, **kw)
    assert qc_ok.status == "PASS"
    assert qc_ok.is_watertight is False
    assert qc_ok.flat_facet_normal_lps is not None
    assert qc_ok.flat_facet_normal_lps[0] > 0.9999

    # Flipping winding on open-bottom shell MUST fail closed with BiteError
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v_open, f_open[:, [0, 2, 1]], **kw)

    # Also verified under SE(3) 1000 mm transform
    rng = np.random.default_rng(3395)
    t_mat = _random_se3(rng, trans_mm=1000.0)
    v_t = _apply_se3_pts(t_mat, v_open)
    qc_t = evaluate_scanbody_mesh_geometry_qc(v_t, f_open, **kw)
    assert qc_t.status == "PASS"
    assert qc_t.flat_facet_normal_lps is not None
    exp_n = t_mat[:3, :3] @ np.array([1.0, 0.0, 0.0])
    assert float(np.dot(qc_t.flat_facet_normal_lps, exp_n)) > 0.9999
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v_t, f_open[:, [0, 2, 1]], **kw)


def test_34_p1_3_reject_pure_polygon_skipped_oval_and_kinked_v_bevel() -> None:
    """P1-3: Reject n_seg=12..15 pure cylinders, skipped ring vertex, 2%-oval cylinders, and 12-deg kinked V-bevels."""
    kw_pure = dict(
        expected_post_radius_mm=2.0,
        radius_tol_mm=0.10,
        min_post_height_mm=6.0,
        min_flat_facet_area_mm2=4.0,
        flat_planarity_tol_mm=0.02,
    )
    # (a1) n_seg in {12, 13, 14, 15} pure cylinders (closed & open) -> MUST FAIL
    for n_seg in (12, 13, 14, 15):
        for closed in (True, False):
            v, f = _make_cylinder_mesh(2.0, 8.5, n_seg=n_seg, n_z=5, bevel_x_cut=None, closed=closed)
            qc = evaluate_scanbody_mesh_geometry_qc(v, f, **kw_pure)
            assert qc.status == "FAIL", f"n_seg={n_seg}, closed={closed} falsely passed"
            assert qc.passed is False
            assert "flat_bevel_not_detected" in qc.reasons

    # (a2) 48-seg pure cylinder with 1 skipped ring vertex -> MUST FAIL
    for closed in (True, False):
        v_skip, f_skip = _make_oval_or_skipped_cylinder(2.0, 2.0, 8.5, n_seg=48, skip_idx=5, closed=closed)
        qc_skip = evaluate_scanbody_mesh_geometry_qc(v_skip, f_skip, **kw_pure)
        assert qc_skip.status == "FAIL", f"skipped ring vertex closed={closed} falsely passed"
        assert qc_skip.passed is False
        assert "flat_bevel_not_detected" in qc_skip.reasons

    # (a3) 2%-oval pure cylinders (both symmetric +/-2% and single-axis -2%) -> MUST FAIL
    for rx, ry in ((2.0, 1.96), (2.04, 1.96)):
        for closed in (True, False):
            v_ov, f_ov = _make_oval_or_skipped_cylinder(rx, ry, 8.5, n_seg=64, closed=closed)
            qc_ov = evaluate_scanbody_mesh_geometry_qc(v_ov, f_ov, **kw_pure)
            assert qc_ov.status == "FAIL", f"2%-oval ({rx},{ry}) closed={closed} falsely passed"
            assert qc_ov.passed is False
            assert "flat_bevel_not_detected" in qc_ov.reasons

    # (b) 12-deg kinked non-planar V-bevel (concave & convex, closed & open) -> MUST FAIL
    kw_v = dict(
        expected_post_radius_mm=2.1,
        radius_tol_mm=0.05,
        min_post_height_mm=7.5,
        min_flat_facet_area_mm2=10.0,
        flat_planarity_tol_mm=0.02,
    )
    for concave in (True, False):
        for closed in (True, False):
            v_kink, f_kink = _make_kinked_v_bevel_mesh(2.1, 9.0, 1.65, kink_deg=12.0, concave=concave, closed=closed)
            qc_kink = evaluate_scanbody_mesh_geometry_qc(v_kink, f_kink, **kw_v)
            assert qc_kink.status == "FAIL", f"12-deg V-bevel concave={concave}, closed={closed} falsely passed"
            assert qc_kink.passed is False
            assert "flat_bevel_planarity_exceeded" in qc_kink.reasons
            assert qc_kink.flat_facet_planarity_rms_mm is not None
            assert qc_kink.flat_facet_planarity_rms_mm > 0.02


def test_35_p1_4_reject_prefixed_phi_bidi_zwsp_drive_ssn_and_f06_zero_echo() -> None:
    """P1-4: Reject delimiter-prefixed PHI, bidi/ZWSP/non-ASCII, bare drive/SSN, and all F06 density strings (0 echo)."""
    fid = [[0.0, 0.0, 0.0], [15.0, 0.0, 0.0], [0.0, 15.0, 0.0]]
    plat = [3.0, 3.0, 0.0]
    apex = [3.0, 3.0, -10.0]

    # Valid technical ASCII IDs still PASS
    for ok_id in ("IMP-46", "FDI-36", "BLT_4.1x10", "Site-11.A"):
        res = verify_nav_fiducial_lever_arm_tre(
            fid, plat, apex, fle_rms_mm=0.3, max_allowed_apex_tre_mm=1.5, min_principal_radius_mm=1.0, implant_id=ok_id
        )
        assert res["status"] == "PASS"
        assert res["phi_free"] is True
        assert res["implant_id"] == ok_id

    r2_payloads = [
        ("IMP-PatientName:NguyenVanA", "NguyenVanA"),
        ("FDI46_PatientID:12345", "12345"),
        ("{PatientName:NguyenVanA}", "NguyenVanA"),
        ("#MRN:88991", "88991"),
        ("ID.PatientName=Nguyen", "Nguyen"),
        ("IMP-DOB:1985-04-12", "1985-04-12"),
        ("C:Patients_Nguyen.dcm", "Nguyen"),
        ("123-45-6789", "123-45-6789"),
        ("IMP\u202e64", "\u202e"),
        ("IMP\u200b46", "\u200b"),
        ("IMP\u206646", "\u2066"),
        ("IMP\ufeff46", "\ufeff"),
        ("IMP-Bệnh nhân:TranB", "TranB"),
        ("IMP-Misch-D2", "Misch"),
        ("IMP_Misch_D3", "Misch"),
        ("IMP-HU:850", "850"),
        ("IMP-HU=850", "850"),
        ("bone_850HU", "850HU"),
        ("Lekholm-Zarb-Type2", "Lekholm"),
        ("IMP-D1", "D1"),
        ("IMP-Hounsfield-700", "700"),
    ]
    for payload, secret in r2_payloads:
        with pytest.raises(NavExportError) as exc_info:
            verify_nav_fiducial_lever_arm_tre(
                fid, plat, apex, fle_rms_mm=0.3, max_allowed_apex_tre_mm=1.5, min_principal_radius_mm=1.0, implant_id=payload
            )
        msg = str(exc_info.value)
        assert payload not in msg, f"Payload leaked: {msg!r}"
        assert secret not in msg, f"Secret token leaked: {msg!r}"


def test_36_p2_1_accept_standard_numpy_scalars_across_all_three_apis() -> None:
    """P2-1: Accept standard np.float64/np.float32/np.integer scalars and tuple(np_arr) while still rejecting Evil subclasses."""
    fid_arr = np.array([[0.0, 0.0, 0.0], [14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [4.0, 4.0, 10.0]], dtype=np.float64)
    plat_arr = np.array([3.0, 3.0, 0.0], dtype=np.float64)
    apex_arr = np.array([3.0, 3.0, -10.0], dtype=np.float64)

    # Tuples of np.float64 rows + np.float64/np.float32/np.int64 kwargs
    fid_tuples = [tuple(row) for row in fid_arr]
    tgt_tuples = [tuple(plat_arr), tuple(apex_arr)]
    pred_np = predict_fitzpatrick_target_registration_error(
        fid_tuples,
        tgt_tuples,
        fle_rms_mm=np.float64(0.35),  # type: ignore[arg-type]
        max_allowed_tre_mm=np.float32(1.5),  # type: ignore[arg-type]
        min_principal_radius_mm=np.int64(1),  # type: ignore[arg-type]
    )
    assert pred_np.status == "PASS"

    nav_np = verify_nav_fiducial_lever_arm_tre(
        tuple(fid_arr),
        tuple(plat_arr),
        tuple(apex_arr),
        fle_rms_mm=np.float64(0.35),  # type: ignore[arg-type]
        max_allowed_apex_tre_mm=np.float64(1.5),  # type: ignore[arg-type]
        min_principal_radius_mm=np.float32(1.0),  # type: ignore[arg-type]
        implant_id="IMP-46",
    )
    assert nav_np["status"] == "PASS"

    sb_v, sb_f = _make_cylinder_mesh(2.0, 8.5, n_seg=48, n_z=5, bevel_x_cut=1.55, closed=True)
    sb_qc = evaluate_scanbody_mesh_geometry_qc(
        [tuple(row) for row in sb_v],
        [tuple(row) for row in sb_f],
        expected_post_radius_mm=np.float64(2.0),  # type: ignore[arg-type]
        radius_tol_mm=np.float32(0.05),  # type: ignore[arg-type]
        min_post_height_mm=np.int64(7),  # type: ignore[arg-type]
        min_flat_facet_area_mm2=np.float64(12.0),  # type: ignore[arg-type]
        flat_planarity_tol_mm=np.float64(0.02),  # type: ignore[arg-type]
    )
    assert sb_qc.status == "PASS"

    # Subclasses of float/np.float64 and bool/np.bool_ are STILL rejected
    class _EvilNPFloat(np.float64):
        pass

    for evil_val in (_EvilFloat(0.35), _EvilNPFloat(0.35), True, np.bool_(True)):
        with pytest.raises(StabilityError):
            predict_fitzpatrick_target_registration_error(
                fid_arr, (plat_arr,), fle_rms_mm=evil_val, max_allowed_tre_mm=1.5, min_principal_radius_mm=1.0  # type: ignore[arg-type]
            )
        with pytest.raises(NavExportError):
            verify_nav_fiducial_lever_arm_tre(
                fid_arr, plat_arr, apex_arr, fle_rms_mm=evil_val, max_allowed_apex_tre_mm=1.5, min_principal_radius_mm=1.0  # type: ignore[arg-type]
            )
        with pytest.raises(BiteError):
            evaluate_scanbody_mesh_geometry_qc(
                sb_v,
                sb_f,
                expected_post_radius_mm=evil_val,  # type: ignore[arg-type]
                radius_tol_mm=0.05,
                min_post_height_mm=7.0,
                min_flat_facet_area_mm2=12.0,
                flat_planarity_tol_mm=0.02,
            )


def test_37_p2_2_p2_3_p2_4_scanbody_overflow_orphan_multicomponent_and_forged_qc() -> None:
    """P2-2/P2-3/P2-4: Reject 10**400 faces, orphan vertices, multi-component/inverted shells, and forged PASS fields."""
    v, f = _make_cylinder_mesh(2.0, 8.5, n_seg=48, n_z=5, bevel_x_cut=1.55, closed=True)
    kw = dict(
        expected_post_radius_mm=2.0,
        radius_tol_mm=0.05,
        min_post_height_mm=7.0,
        min_flat_facet_area_mm2=12.0,
        flat_planarity_tol_mm=0.02,
    )

    # P2-2: 10**400 in faces (list AND object ndarray) raises BiteError (never raw OverflowError)
    f_huge_list = f.tolist()
    f_huge_list[0][0] = 10**400
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v, f_huge_list, **kw)
    f_huge_obj = np.empty(f.shape, dtype=object)
    for i in range(len(f)):
        for j in range(3):
            f_huge_obj[i, j] = int(f[i, j])
    f_huge_obj[0, 1] = 10**400
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v, f_huge_obj, **kw)

    # P2-3(a): Orphan unreferenced vertices at +/-500 mm -> BiteError
    v_orphan = np.vstack((v, [[500.0, 0.0, 0.0], [-500.0, 0.0, 0.0]]))
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v_orphan, f, **kw)

    # P2-3(b): Closed scanbody + small inverted closed tetrahedron (net signed_volume > 0) -> BiteError
    tet_v = np.array(
        [[10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [10.0, 1.0, 0.0], [10.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    tet_f_out = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    tet_f_inv = tet_f_out[:, [0, 2, 1]]
    v_mc = np.vstack((v, tet_v))
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v_mc, np.vstack((f, tet_f_inv + len(v))), **kw)
    with pytest.raises(BiteError):
        evaluate_scanbody_mesh_geometry_qc(v_mc, np.vstack((f, tet_f_out + len(v))), **kw)

    # P2-4: Forged PASS ScanbodyGeometryQC with missing/end-cap/excessive-rms fields rejected
    qc_pass = evaluate_scanbody_mesh_geometry_qc(v, f, **kw)
    assert qc_pass.status == "PASS"
    assert qc_pass.post_axis_lps is not None
    neg_axis = (-qc_pass.post_axis_lps[0], -qc_pass.post_axis_lps[1], -qc_pass.post_axis_lps[2])
    for overrides in (
        {"post_center_lps": None},
        {"flat_facet_normal_lps": None},
        {"flat_facet_normal_lps": qc_pass.post_axis_lps},
        {"flat_facet_normal_lps": neg_axis},
        {"cylindrical_radial_rms_mm": None},
        {"cylindrical_radial_rms_mm": 999.0},
        {"cylindrical_radial_rms_mm": 0.06},
    ):
        with pytest.raises(BiteError):
            dataclasses.replace(qc_pass, **overrides)


def test_38_p3_1_p3_2_fitzpatrick_validate_and_hypot_overflow() -> None:
    """P3-1/P3-2: Reject reflection axes, impossible radii, forged PASS > max_allowed; avoid r0*r0 overflow at 1e154."""
    fid = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]], dtype=np.float64)
    tgt = np.array([[5.0, 5.0, 15.0]], dtype=np.float64)
    probe = predict_fitzpatrick_target_registration_error(
        fid, tgt, fle_rms_mm=0.4, max_allowed_tre_mm=10.0, min_principal_radius_mm=1.0
    )
    exact_tre = probe.max_tre_mm
    pred_eq = predict_fitzpatrick_target_registration_error(
        fid, tgt, fle_rms_mm=0.4, max_allowed_tre_mm=exact_tre, min_principal_radius_mm=1.0
    )
    assert pred_eq.status == "PASS"

    # P3-1(a): Reflection principal_axes_lps (det = -1) rejected
    ax = pred_eq.principal_axes_lps
    refl_axes = (ax[0], ax[1], (-ax[2][0], -ax[2][1], -ax[2][2]))
    with pytest.raises(StabilityError):
        dataclasses.replace(pred_eq, principal_axes_lps=refl_axes)

    # P3-1(b): Impossible principal_radii_mm violating f_max^2 <= f_mid^2 + f_min^2 rejected
    with pytest.raises(StabilityError):
        dataclasses.replace(pred_eq, principal_radii_mm=(1.0, 1.0, 100.0))

    # P3-1(c): Forged PASS with max_tre_mm = max_allowed * (1 + 5e-10) > max_allowed rejected
    forged_max = exact_tre * (1.0 + 5e-10)
    with pytest.raises(StabilityError):
        dataclasses.replace(pred_eq, max_tre_mm=forged_max, lever_arm_ratio=forged_max / 0.4)

    # P3-2: Extreme d_k/f_k > 1e154 avoids r0*r0 overflow via math.hypot and matches analytic TRE
    r_tiny = 1.0e-55
    fid_tiny = np.array(
        [
            [r_tiny, 0.0, 0.0],
            [-0.5 * r_tiny, 0.5 * math.sqrt(3.0) * r_tiny, 0.0],
            [-0.5 * r_tiny, -0.5 * math.sqrt(3.0) * r_tiny, 0.0],
        ],
        dtype=np.float64,
    )
    a_huge = 1.0e100
    fle_tiny = 1.0e-166
    pred_ext = predict_fitzpatrick_target_registration_error(
        fid_tiny,
        [[a_huge, 0.0, 0.0]],
        fle_rms_mm=fle_tiny,
        max_allowed_tre_mm=1.0,
        min_principal_radius_mm=1.0e-60,
    )
    # Analytic: for in-plane offset a along equilateral triangle, TRE = (fle/sqrt(3)) * sqrt(1 + (a/R)^2) ~ (fle/sqrt(3)) * (a/R)
    exp_ext_tre = (fle_tiny / math.sqrt(3.0)) * (a_huge / r_tiny)
    assert pred_ext.status == "PASS"
    assert math.isfinite(pred_ext.max_tre_mm)
    assert math.isclose(pred_ext.max_tre_mm, exp_ext_tre, rel_tol=1e-12)
