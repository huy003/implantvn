"""Synthetic 3D curved dental arch CBCT phantom with exact analytic ground truth.

100% SYNTHETIC — NOT patient data.

Canonical coordinate frame: ``CBCT_LPS`` (mm):
- ``+X`` = Patient Left (Q2 ``21..28``, Q3 ``31..38``)
- ``-X`` = Patient Right (Q1 ``11..18``, Q4 ``41..48``)
- ``-Y`` = Patient Anterior (central incisors ``11/21/31/41`` most anterior)
- ``+Y`` = Patient Posterior (molars ``18/28/38/48`` most posterior)
- ``+Z`` = Patient Superior (maxillary arch ``Q1/Q2`` superior to mandibular ``Q4/Q3``)

Key design properties:
1. **Exact analytic arch geometry:**
   - Primary asymmetric elliptical horseshoe curve ``C(u)`` for ``u in [-1, 1]``
     with 64-point Gauss-Legendre quadrature exact to ``< 1e-12 mm`` (verified
     against 128-point quadrature), exact arc-length inverse ``u(s)``, unit
     Right->Left tangent ``T(s)``, and unit outward buccal normal ``N_buccal(s)``.
   - Additional closed-form curve generators: textbook dental catenary
     ``y(x) = y_ant + b * (cosh(x / b) - 1)`` with closed-form arc length
     ``b * (sinh(w_left / b) + sinh(w_right / b))``, circular arc
     ``L = 2 * R * half_angle``, and 3D non-planar Curve-of-Spee arch.
2. **Realistic asymmetric dentition & Demo V1 clinical scenarios:**
   - Supports ``"full"`` (32 teeth), ``"missing_r46"`` (R46 absent, R36 present),
     ``"missing_r16"`` (R16 absent, R26 present), ``"missing_r46_no_wisdom"``,
     ``"missing_r16_no_wisdom"``, and single-arch ``upper_only_*`` / ``lower_only_*``.
   - Left vs Right arch geometry and tooth spacing/sizes are asymmetric so
     any Left-Right flip (``x -> -x`` or Q1<->Q2 / Q4<->Q3 swap) is immediately
     detectable and breaks FDI numbering.
   - Closed-form crown + tapered-root frustum geometry gives exact analytic 3D
     ``CBCT_LPS`` centroids and clean ``>= 2.0 mm`` interproximal gaps so
     adjacent teeth never merge on standard, flipped, or obliquely rotated grids.
3. **Affine invariance & adversarial variants:**
   - Supports identity, voxel-flipped, 90-deg rotated, and arbitrary oblique
     SE(3)-rotated ``Volume`` acquisitions (all right-handed ``det > 0``) plus
     optional DICOM series export via ``ivn.geom.dicom_write.write_dicom``.
   - Provides corrupt/adversarial variants (empty masks, bare ndarray,
     mismatched/shifted/flipped/left-handed affines, out-of-FOV / too-few /
     duplicate / collinear / non-monotone / self-intersecting control points).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence
import uuid

import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
from scipy.spatial import cKDTree

from .dicom_io import Volume
from .dicom_write import write_dicom
from .grid import LabelMap, validate_voxel_affine

BOX_MIN = np.array([-42.0, -35.0, -28.0], dtype=np.float64)
BOX_MAX = np.array([44.0, 42.0, 28.0], dtype=np.float64)
DEFAULT_SPACING: tuple[float, float, float] = (0.40, 0.35, 0.45)

BACKGROUND_VALUE = 0.0
BONE_VALUE = 1100.0
ROOT_VALUE = 1800.0
CROWN_VALUE = 2400.0
FIDUCIAL_VALUE = 3200.0

UPPER_FDI_LR: tuple[int, ...] = (
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
)
LOWER_FDI_LR: tuple[int, ...] = (
    48, 47, 46, 45, 44, 43, 42, 41,
    31, 32, 33, 34, 35, 36, 37, 38,
)
PERMANENT_FDI_ALL: tuple[int, ...] = tuple(sorted(UPPER_FDI_LR + LOWER_FDI_LR))
THIRD_MOLAR_FDI: frozenset[int] = frozenset({18, 28, 38, 48})

ARCH_SCENARIOS: tuple[str, ...] = (
    "full",
    "missing_r46",
    "missing_r16",
    "missing_r46_no_wisdom",
    "missing_r16_no_wisdom",
    "upper_only_full",
    "upper_only_missing_r16",
    "lower_only_full",
    "lower_only_missing_r46",
)

# Tooth slot table indexed 1..8 (central incisor -> 3rd molar):
# (d_s_from_midline_mm, r_md_mm, r_bl_mm)
_TOOTH_SLOT_SPECS: dict[int, tuple[float, float, float]] = {
    1: (4.0, 2.5, 2.9),
    2: (10.8, 2.2, 2.7),
    3: (18.0, 2.6, 3.3),
    4: (25.6, 2.4, 3.5),
    5: (33.4, 2.4, 3.5),
    6: (42.0, 3.5, 4.2),
    7: (50.8, 3.3, 4.0),
    8: (59.6, 3.0, 3.7),
}

# Asymmetric Left/Right scaling factors (Right=1.00, Left=1.03 for spacing; distinct BL radii)
_LEFT_S_SCALE = 1.03
_LEFT_BL_BONUS_MM = 0.25

# Vertical crown/root geometry (measured from z_midline = z_shift_mm)
_CROWN_OCCLUSAL_OFFSET_MM = 2.5
_CROWN_HEIGHT_MM = 7.5
_ROOT_HEIGHT_MM = 8.5
_ROOT_TAPER_ALPHA = 0.55

# Closed-form frustum volume/moment constants for r(t) = 1 - alpha * t, t in [0, 1]
_ROOT_I0 = 1.0 - _ROOT_TAPER_ALPHA + (_ROOT_TAPER_ALPHA ** 2) / 3.0
_ROOT_I1 = 0.5 - (2.0 * _ROOT_TAPER_ALPHA) / 3.0 + (_ROOT_TAPER_ALPHA ** 2) / 4.0
_ROOT_T_BAR = _ROOT_I1 / _ROOT_I0

_GL_NODES_64, _GL_WEIGHTS_64 = np.polynomial.legendre.leggauss(64)
_GL_NODES_128, _GL_WEIGHTS_128 = np.polynomial.legendre.leggauss(128)


@dataclass(frozen=True)
class HorseshoeArchModel:
    """Analytic asymmetric elliptical dental arch centerline in ``CBCT_LPS`` (mm).

    For ``u in [-1, 1]`` and ``phi = theta_max * u``:
        ``x(u) = a_x * sin(phi) + alpha_x * u**2``
        ``y(u) = y_ant + b_y * (1 - cos(phi)) + alpha_y * u**3``
        ``z(u) = z_0 + c_z * u**2``

    At ``u = 0`` (midline), ``x = 0``, ``y'(0) = 0``, and ``y''(0) > 0``, so
    ``u = 0`` is the unique global anterior minimum of ``y`` while ``alpha_x``
    and ``alpha_y`` introduce realistic Right-vs-Left geometric asymmetry.
    """

    a_x: float = 32.0
    b_y: float = 48.0
    y_ant: float = -25.0
    theta_max: float = 1.75
    alpha_x: float = 1.4
    alpha_y: float = 1.8
    z_0: float = 0.0
    c_z: float = 0.0

    def eval_raw(self, u: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``(points_lps, deriv_lps, speed)`` at parameter ``u``."""
        u_arr = np.asarray(u, dtype=np.float64)
        phi = self.theta_max * u_arr
        x = self.a_x * np.sin(phi) + self.alpha_x * (u_arr ** 2)
        y = self.y_ant + self.b_y * (1.0 - np.cos(phi)) + self.alpha_y * (u_arr ** 3)
        z = self.z_0 + self.c_z * (u_arr ** 2)

        dx = self.a_x * self.theta_max * np.cos(phi) + 2.0 * self.alpha_x * u_arr
        dy = self.b_y * self.theta_max * np.sin(phi) + 3.0 * self.alpha_y * (u_arr ** 2)
        dz = 2.0 * self.c_z * u_arr

        pts = np.stack([x, y, z], axis=-1)
        deriv = np.stack([dx, dy, dz], axis=-1)
        speed = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        return pts, deriv, speed

    def eval_frame(self, u: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return ``(point_lps, unit_tangent_lps, unit_buccal_normal_lps, speed)`` at scalar ``u``."""
        pts, deriv, speed_arr = self.eval_raw(float(u))
        sp = float(speed_arr)
        tan = deriv / sp
        txy_norm = float(math.hypot(float(tan[0]), float(tan[1])))
        tx_u = float(tan[0]) / txy_norm
        ty_u = float(tan[1]) / txy_norm
        # Outward labial/buccal normal in axial XY plane: t_xy x +Z = (ty_u, -tx_u, 0)
        buccal = np.array([ty_u, -tx_u, 0.0], dtype=np.float64)
        return pts, tan, buccal, sp

    def arc_length_at_u(self, u: float, *, n_quad: int = 64) -> float:
        """Exact arc length from ``-1.0`` to ``u`` via Gauss-Legendre quadrature."""
        u_val = float(u)
        if u_val <= -1.0:
            return 0.0
        nodes, weights = (_GL_NODES_64, _GL_WEIGHTS_64) if n_quad == 64 else (_GL_NODES_128, _GL_WEIGHTS_128)
        t_nodes = 0.5 * (u_val + 1.0) * nodes + 0.5 * (u_val - 1.0)
        _, _, sp = self.eval_raw(t_nodes)
        return float(0.5 * (u_val + 1.0) * np.sum(weights * sp))

    @property
    def total_arc_length_mm(self) -> float:
        """Total exact analytic arc length over ``u in [-1, 1]`` (mm)."""
        return self.arc_length_at_u(1.0, n_quad=64)

    @property
    def midline_s_mm(self) -> float:
        """Exact arc-length coordinate at the anterior midline ``u = 0.0`` (mm)."""
        return self.arc_length_at_u(0.0, n_quad=64)

    def u_from_s(self, s_mm: float) -> float:
        """Invert ``s(u) = s_mm`` to machine precision via safeguarded Newton."""
        total_len = self.total_arc_length_mm
        if s_mm <= 0.0:
            return -1.0
        if s_mm >= total_len:
            return 1.0
        lo, hi = -1.0, 1.0
        u = -1.0 + 2.0 * (s_mm / total_len)
        for _ in range(24):
            err = self.arc_length_at_u(u) - s_mm
            if abs(err) < 1e-13:
                return u
            if err < 0.0:
                lo = u
            else:
                hi = u
            _, _, sp = self.eval_raw(u)
            cand = u - err / float(sp)
            if lo < cand < hi:
                u = cand
            else:
                u = 0.5 * (lo + hi)
        return u

    def point_and_frame_at_s(self, s_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``(point_lps, unit_tangent, unit_buccal_normal)`` at exact arc length ``s_mm``."""
        u = self.u_from_s(float(s_mm))
        pt, tan, buc, _ = self.eval_frame(u)
        return pt, tan, buc

    def sample_control_points(
        self,
        n_points: int = 13,
        *,
        non_uniform: bool = False,
        z_override: float | None = None,
    ) -> dict[str, Any]:
        """Sample ordered Right -> Left 3D control points with exact analytic arc-length GT."""
        if n_points < 3:
            raise ValueError(f"n_points must be >= 3, got {n_points}")
        if z_override is not None and self.c_z != 0.0:
            raise ValueError(
                "z_override cannot be combined with non-zero c_z without altering 3D arc length"
            )
        if non_uniform:
            lin = np.linspace(-1.0, 1.0, n_points)
            # Smooth non-uniform distortion fixing endpoints -1 and +1 while keeping strict monotonicity
            u_vals = np.sin(0.5 * math.pi * lin) * 0.35 + lin * 0.65
            u_vals[0] = -1.0
            u_vals[-1] = 1.0
        else:
            u_vals = np.linspace(-1.0, 1.0, n_points)

        pts, _, _ = self.eval_raw(u_vals)
        if z_override is not None:
            pts[:, 2] = float(z_override)
        return {
            "control_points_lps": pts,
            "gt_arch_length_mm": self.total_arc_length_mm,
            "gt_midline_s_mm": self.midline_s_mm,
            "u_values": u_vals,
        }


def analytic_catenary_arch(
    *,
    b: float = 18.0,
    w_right: float = 32.5,
    w_left: float = 34.0,
    y_ant: float = -25.0,
    z_mm: float = 0.0,
    n_points: int = 13,
    non_uniform: bool = False,
) -> dict[str, Any]:
    """Build closed-form dental catenary curve ``y(x) = y_ant + b * (cosh(x / b) - 1)``.

    Exact closed-form arc length:
        ``L = b * (sinh(w_left / b) + sinh(w_right / b))``
    Exact closed-form midline (``x = 0``):
        ``s_midline = b * sinh(w_right / b)``
    """
    if b <= 0.0 or w_right <= 0.0 or w_left <= 0.0 or n_points < 3:
        raise ValueError("Invalid catenary parameters")
    if non_uniform:
        lin = np.linspace(-1.0, 1.0, n_points)
        t = 0.65 * lin + 0.35 * np.sin(0.5 * math.pi * lin)
        t[0], t[-1] = -1.0, 1.0
        xs = np.where(t < 0.0, t * w_right, t * w_left)
    else:
        xs = np.linspace(-w_right, w_left, n_points)
    ys = y_ant + b * (np.cosh(xs / b) - 1.0)
    zs = np.full_like(xs, float(z_mm))
    pts = np.column_stack([xs, ys, zs])
    gt_len = float(b * (math.sinh(w_left / b) + math.sinh(w_right / b)))
    gt_mid = float(b * math.sinh(w_right / b))
    return {
        "control_points_lps": pts,
        "gt_arch_length_mm": gt_len,
        "gt_midline_s_mm": gt_mid,
    }


def analytic_circular_arc_arch(
    *,
    radius_mm: float = 28.0,
    half_angle_rad: float = 1.65,
    center_y_mm: float = 6.0,
    z_mm: float = 0.0,
    n_points: int = 13,
) -> dict[str, Any]:
    """Build closed-form circular dental arch with ``L = 2 * radius_mm * half_angle_rad``."""
    if radius_mm <= 0.0 or half_angle_rad <= 0.0 or half_angle_rad >= math.pi or n_points < 3:
        raise ValueError("Invalid circular arc parameters")
    # phi = -half_angle (Right -X) -> 0 (Anterior -Y) -> +half_angle (Left +X)
    phis = np.linspace(-half_angle_rad, half_angle_rad, n_points)
    xs = radius_mm * np.sin(phis)
    ys = center_y_mm - radius_mm * np.cos(phis)
    zs = np.full_like(xs, float(z_mm))
    pts = np.column_stack([xs, ys, zs])
    gt_len = float(2.0 * radius_mm * half_angle_rad)
    return {
        "control_points_lps": pts,
        "gt_arch_length_mm": gt_len,
        "gt_midline_s_mm": float(radius_mm * half_angle_rad),
    }


def analytic_3d_spee_arch(
    *,
    z_0: float = 0.0,
    z_spee: float = 4.0,
    n_points: int = 15,
) -> dict[str, Any]:
    """Build genuine 3D non-planar Curve-of-Spee horseshoe with exact 3D arc length."""
    model = HorseshoeArchModel(z_0=float(z_0), c_z=float(z_spee))
    return model.sample_control_points(n_points=n_points, non_uniform=False)


def _rotation_matrix_euler_xyz(angles_deg: tuple[float, float, float]) -> np.ndarray:
    """Pure-numpy extrinsic XYZ Euler rotation matrix in SO(3) (det == +1)."""
    rx, ry, rz = (math.radians(float(a)) for a in angles_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return mz @ my @ mx


def make_arch_grid(
    row_dir: tuple[float, float, float] = (1.0, 0.0, 0.0),
    col_dir: tuple[float, float, float] = (0.0, 1.0, 0.0),
    spacing: tuple[float, float, float] = DEFAULT_SPACING,
    *,
    rotation_deg: tuple[float, float, float] | None = None,
    z_shift_mm: float = 0.0,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Build a right-handed voxel->LPS affine and ``(nk, nj, ni)`` shape covering the arch FOV."""
    sp = np.asarray(spacing, dtype=np.float64)
    if sp.shape != (3,) or not np.all(np.isfinite(sp)) or np.any(sp <= 0.0):
        raise ValueError(f"spacing must be 3 positive finite floats, got {spacing!r}")
    sx, sy, sz = float(sp[0]), float(sp[1]), float(sp[2])

    bmin = BOX_MIN + np.array([0.0, 0.0, float(z_shift_mm)], dtype=np.float64)
    bmax = BOX_MAX + np.array([0.0, 0.0, float(z_shift_mm)], dtype=np.float64)

    if rotation_deg is not None:
        rot = _rotation_matrix_euler_xyz(rotation_deg)
    else:
        r_vec = np.asarray(row_dir, dtype=np.float64)
        c_vec = np.asarray(col_dir, dtype=np.float64)
        if r_vec.shape != (3,) or c_vec.shape != (3,):
            raise ValueError("row_dir and col_dir must be 3-vectors")
        if abs(np.linalg.norm(r_vec) - 1.0) > 1e-6 or abs(np.linalg.norm(c_vec) - 1.0) > 1e-6:
            raise ValueError("row_dir and col_dir must be unit vectors")
        if abs(float(np.dot(r_vec, c_vec))) > 1e-6:
            raise ValueError("row_dir and col_dir must be orthogonal")
        n_vec = np.cross(r_vec, c_vec)
        rot = np.column_stack([r_vec, c_vec, n_vec])

    # Transform all 8 bounding-box corners into the rotated voxel basis so the grid encloses bmin..bmax
    corners = np.array(
        [
            [cx, cy, cz]
            for cx in (bmin[0], bmax[0])
            for cy in (bmin[1], bmax[1])
            for cz in (bmin[2], bmax[2])
        ],
        dtype=np.float64,
    )
    local_corners = (rot.T @ corners.T).T
    local_min = local_corners.min(axis=0) - 0.5 * sp
    local_max = local_corners.max(axis=0) + 0.5 * sp
    ext = local_max - local_min
    ni = int(math.ceil(ext[0] / sx)) + 1
    nj = int(math.ceil(ext[1] / sy)) + 1
    nk = int(math.ceil(ext[2] / sz)) + 1

    aff = np.eye(4, dtype=np.float64)
    aff[:3, 0] = rot[:, 0] * sx
    aff[:3, 1] = rot[:, 1] * sy
    aff[:3, 2] = rot[:, 2] * sz
    aff[:3, 3] = rot @ local_min
    validate_voxel_affine(aff, name="arch_grid.affine")
    return aff, (nk, nj, ni)


def _scenario_present_fdi(scenario: str) -> tuple[tuple[int, ...], str]:
    """Return ``(sorted_present_fdi, arch_jaw)`` for a named clinical scenario."""
    if scenario not in ARCH_SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {ARCH_SCENARIOS}")
    if scenario == "full":
        return PERMANENT_FDI_ALL, "combined"
    if scenario == "missing_r46":
        return tuple(f for f in PERMANENT_FDI_ALL if f != 46), "combined"
    if scenario == "missing_r16":
        return tuple(f for f in PERMANENT_FDI_ALL if f != 16), "combined"
    if scenario == "missing_r46_no_wisdom":
        return tuple(f for f in PERMANENT_FDI_ALL if f != 46 and f not in THIRD_MOLAR_FDI), "combined"
    if scenario == "missing_r16_no_wisdom":
        return tuple(f for f in PERMANENT_FDI_ALL if f != 16 and f not in THIRD_MOLAR_FDI), "combined"
    if scenario == "upper_only_full":
        return tuple(sorted(UPPER_FDI_LR)), "upper"
    if scenario == "upper_only_missing_r16":
        return tuple(sorted(f for f in UPPER_FDI_LR if f != 16)), "upper"
    if scenario == "lower_only_full":
        return tuple(sorted(LOWER_FDI_LR)), "lower"
    if scenario == "lower_only_missing_r46":
        return tuple(sorted(f for f in LOWER_FDI_LR if f != 46)), "lower"
    raise ValueError(f"Unhandled scenario {scenario!r}")


def _tooth_analytic_spec(
    fdi: int,
    arch_model: HorseshoeArchModel,
    z_shift_mm: float,
) -> dict[str, Any]:
    """Compute exact analytic 3D CBCT_LPS geometry and centroid for permanent tooth ``fdi``."""
    quadrant = fdi // 10
    slot = fdi % 10
    d_s_base, r_md_base, r_bl_base = _TOOTH_SLOT_SPECS[slot]
    is_left = quadrant in (2, 3)
    is_upper = quadrant in (1, 2)

    s_mid = arch_model.midline_s_mm
    if is_left:
        d_s = d_s_base * _LEFT_S_SCALE
        s_mm = s_mid + d_s
        r_md = r_md_base * _LEFT_S_SCALE
        r_bl = r_bl_base + _LEFT_BL_BONUS_MM
    else:
        s_mm = s_mid - d_s_base
        r_md = r_md_base
        r_bl = r_bl_base

    pt_arch, tan, buc = arch_model.point_and_frame_at_s(s_mm)
    # Exact closed-form z centroid for crown cylinder + tapered root frustum
    if is_upper:
        z_c0 = z_shift_mm + _CROWN_OCCLUSAL_OFFSET_MM
        z_c1 = z_c0 + _CROWN_HEIGHT_MM
        z_r1 = z_c1 + _ROOT_HEIGHT_MM
        z_c_bar = 0.5 * (z_c0 + z_c1)
        z_r_bar = z_c1 + _ROOT_T_BAR * _ROOT_HEIGHT_MM
    else:
        z_c1 = z_shift_mm - _CROWN_OCCLUSAL_OFFSET_MM
        z_c0 = z_c1 - _CROWN_HEIGHT_MM
        z_r1 = z_c0 - _ROOT_HEIGHT_MM
        z_c_bar = 0.5 * (z_c0 + z_c1)
        z_r_bar = z_c0 - _ROOT_T_BAR * _ROOT_HEIGHT_MM

    z_centroid = (
        _CROWN_HEIGHT_MM * z_c_bar + (_ROOT_HEIGHT_MM * _ROOT_I0) * z_r_bar
    ) / (_CROWN_HEIGHT_MM + _ROOT_HEIGHT_MM * _ROOT_I0)

    centroid_lps = (float(pt_arch[0]), float(pt_arch[1]), float(z_centroid))
    return {
        "fdi": fdi,
        "quadrant": quadrant,
        "jaw": "upper" if is_upper else "lower",
        "s_mm": float(s_mm),
        "centroid_lps": centroid_lps,
        "arch_xy": (float(pt_arch[0]), float(pt_arch[1])),
        "tangent": tan,
        "buccal_normal": buc,
        "r_md_mm": float(r_md),
        "r_bl_mm": float(r_bl),
        "crown_z_bounds": (float(min(z_c0, z_c1)), float(max(z_c0, z_c1))),
        "root_z_bounds": (float(min(z_c1 if is_upper else z_c0, z_r1)), float(max(z_c1 if is_upper else z_c0, z_r1))),
    }


def _voxel_bbox_slices(
    affine: np.ndarray,
    shape: tuple[int, int, int],
    lps_min: np.ndarray,
    lps_max: np.ndarray,
) -> tuple[slice, slice, slice]:
    """Map an LPS axis-aligned bounding box into clipped ``[k, j, i]`` array slices."""
    inv_aff = np.linalg.inv(affine)
    corners = np.array(
        [
            [cx, cy, cz, 1.0]
            for cx in (lps_min[0], lps_max[0])
            for cy in (lps_min[1], lps_max[1])
            for cz in (lps_min[2], lps_max[2])
        ],
        dtype=np.float64,
    )
    ijk = (inv_aff @ corners.T)[:3]
    lo = np.floor(ijk.min(axis=1)).astype(int) - 1
    hi = np.ceil(ijk.max(axis=1)).astype(int) + 2
    i0, j0, k0 = max(0, int(lo[0])), max(0, int(lo[1])), max(0, int(lo[2]))
    i1, j1, k1 = min(shape[2], int(hi[0])), min(shape[1], int(hi[1])), min(shape[0], int(hi[2]))
    return slice(k0, k1), slice(j0, j1), slice(i0, i1)


def _rasterize_alveolar_bone(
    affine: np.ndarray,
    shape: tuple[int, int, int],
    arch_model: HorseshoeArchModel,
    arch_jaw: str,
    z_shift_mm: float,
) -> np.ndarray:
    """Rasterize synthetic maxillary/mandibular alveolar bone ridge along the arch curve."""
    nk, nj, ni = shape
    u_dense = np.linspace(-1.0, 1.0, 320)
    arch_pts, _, _ = arch_model.eval_raw(u_dense)
    arch_xy = arch_pts[:, :2]  # (320, 2)
    xy_tree = cKDTree(arch_xy)
    ridge_half_w = 5.5
    xy_min = arch_xy.min(axis=0) - ridge_half_w
    xy_max = arch_xy.max(axis=0) + ridge_half_w

    bone_mask = np.zeros(shape, dtype=bool)
    z_bands: list[tuple[float, float]] = []
    if arch_jaw in ("upper", "combined"):
        z_bands.append((z_shift_mm + 5.5, z_shift_mm + 21.5))
    if arch_jaw in ("lower", "combined"):
        z_bands.append((z_shift_mm - 21.5, z_shift_mm - 5.5))

    z_lo_all = min(b[0] for b in z_bands)
    z_hi_all = max(b[1] for b in z_bands)
    sk, sj, si = _voxel_bbox_slices(
        affine,
        shape,
        np.array([xy_min[0], xy_min[1], z_lo_all], dtype=np.float64),
        np.array([xy_max[0], xy_max[1], z_hi_all], dtype=np.float64),
    )
    if sk.start >= sk.stop or sj.start >= sj.stop or si.start >= si.stop:
        return bone_mask

    # Process slice-by-slice within the tight LPS bounding box using fast C cKDTree
    j_idx, i_idx = np.meshgrid(
        np.arange(sj.start, sj.stop, dtype=np.float64),
        np.arange(si.start, si.stop, dtype=np.float64),
        indexing="ij",
    )
    n_xy = i_idx.size
    ones_xy = np.ones(n_xy, dtype=np.float64)
    i_flat = i_idx.ravel()
    j_flat = j_idx.ravel()
    sub_nj = sj.stop - sj.start
    sub_ni = si.stop - si.start

    # Check if voxel k-axis is purely aligned with LPS Z so 2D cKDTree runs once instead of nk times
    k_axis = affine[:3, 2]
    is_z_aligned = abs(float(k_axis[0])) < 1e-9 and abs(float(k_axis[1])) < 1e-9
    if is_z_aligned:
        ijk1 = np.stack([i_flat, j_flat, np.zeros(n_xy, dtype=np.float64), ones_xy], axis=0)
        xy_grid = (affine @ ijk1)[:2].T
        in_xy_box = (
            (xy_grid[:, 0] >= xy_min[0])
            & (xy_grid[:, 0] <= xy_max[0])
            & (xy_grid[:, 1] >= xy_min[1])
            & (xy_grid[:, 1] <= xy_max[1])
        )
        near_2d = np.zeros(n_xy, dtype=bool)
        if in_xy_box.any():
            dists, _ = xy_tree.query(xy_grid[in_xy_box])
            near_2d[in_xy_box] = dists <= ridge_half_w
        near_2d_sub = near_2d.reshape(sub_nj, sub_ni)
        ks = np.arange(sk.start, sk.stop, dtype=np.float64)
        z_per_k = float(affine[2, 3]) + float(affine[2, 2]) * ks
        for idx_k, z_val in enumerate(z_per_k):
            if any(zlo <= float(z_val) <= zhi for zlo, zhi in z_bands):
                bone_mask[sk.start + idx_k, sj, si] = near_2d_sub
        return bone_mask

    for k in range(sk.start, sk.stop):
        ijk1 = np.stack([i_flat, j_flat, np.full(n_xy, float(k)), ones_xy], axis=0)
        xyz = (affine @ ijk1)[:3].T
        z_vals = xyz[:, 2]
        in_cand = np.zeros(n_xy, dtype=bool)
        for zlo, zhi in z_bands:
            in_cand |= (z_vals >= zlo) & (z_vals <= zhi)
        in_cand &= (
            (xyz[:, 0] >= xy_min[0])
            & (xyz[:, 0] <= xy_max[0])
            & (xyz[:, 1] >= xy_min[1])
            & (xyz[:, 1] <= xy_max[1])
        )
        if not in_cand.any():
            continue
        dists, _ = xy_tree.query(xyz[in_cand, :2])
        slice_mask = np.zeros(n_xy, dtype=bool)
        slice_mask[in_cand] = dists <= ridge_half_w
        bone_mask[k, sj, si] = slice_mask.reshape(sub_nj, sub_ni)
    return bone_mask


def _rasterize_tooth_into_masks(
    affine: np.ndarray,
    shape: tuple[int, int, int],
    spec: dict[str, Any],
    crown_mask: np.ndarray,
    root_mask: np.ndarray,
) -> None:
    """Rasterize a single tooth (crown + tapered root) within its tight LPS bounding box."""
    r_bl = spec["r_bl_mm"]
    r_md = spec["r_md_mm"]
    r_max = max(r_bl, r_md) + 1.0
    cz0, cz1 = spec["crown_z_bounds"]
    rz0, rz1 = spec["root_z_bounds"]
    z_lo = min(cz0, rz0) - 0.5
    z_hi = max(cz1, rz1) + 0.5
    ax_x, ax_y = spec["arch_xy"]
    lps_min = np.array([ax_x - r_max, ax_y - r_max, z_lo], dtype=np.float64)
    lps_max = np.array([ax_x + r_max, ax_y + r_max, z_hi], dtype=np.float64)

    sk, sj, si = _voxel_bbox_slices(affine, shape, lps_min, lps_max)
    if sk.start >= sk.stop or sj.start >= sj.stop or si.start >= si.stop:
        return

    kk, jj, ii = np.meshgrid(
        np.arange(sk.start, sk.stop, dtype=np.float64),
        np.arange(sj.start, sj.stop, dtype=np.float64),
        np.arange(si.start, si.stop, dtype=np.float64),
        indexing="ij",
    )
    ijk1 = np.stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)], axis=0)
    xyz = (affine @ ijk1)[:3].T
    rel_xy = xyz[:, :2] - np.array([ax_x, ax_y], dtype=np.float64)
    buc_xy = spec["buccal_normal"][:2]
    tan_xy = spec["tangent"][:2]
    u_b = rel_xy @ buc_xy
    v_m = rel_xy @ tan_xy
    w_z = xyz[:, 2]

    in_crown = (w_z >= cz0) & (w_z <= cz1) & (((u_b / r_bl) ** 2 + (v_m / r_md) ** 2) <= 1.0)
    if spec["jaw"] == "upper":
        t_root = (w_z - rz0) / _ROOT_HEIGHT_MM
    else:
        t_root = (rz1 - w_z) / _ROOT_HEIGHT_MM
    in_root_z = (w_z > rz0 if spec["jaw"] == "upper" else w_z < rz1) & (t_root >= 0.0) & (t_root <= 1.0)
    f_taper = np.where(in_root_z, 1.0 - _ROOT_TAPER_ALPHA * np.clip(t_root, 0.0, 1.0), 1.0)
    in_root = in_root_z & (((u_b / (r_bl * f_taper)) ** 2 + (v_m / (r_md * f_taper)) ** 2) <= 1.0)

    sub_shape = (sk.stop - sk.start, sj.stop - sj.start, si.stop - si.start)
    crown_mask[sk, sj, si] |= in_crown.reshape(sub_shape)
    root_mask[sk, sj, si] |= in_root.reshape(sub_shape)


def build_arch_phantom(
    *,
    scenario: str = "missing_r46",
    spacing: tuple[float, float, float] = DEFAULT_SPACING,
    row_dir: tuple[float, float, float] = (1.0, 0.0, 0.0),
    col_dir: tuple[float, float, float] = (0.0, 1.0, 0.0),
    rotation_deg: tuple[float, float, float] | None = None,
    z_shift_mm: float = 0.0,
    noise_sd: float = 20.0,
    seed: int = 0,
    fiducials: Sequence[tuple[float, float, float]] = (),
    fiducial_radius_mm: float = 1.15,
    n_control_points: int = 13,
    non_uniform_control_points: bool = False,
) -> dict[str, Any]:
    """Generate a deterministic 3D curved dental arch CBCT ``Volume`` + ``LabelMap`` + analytic GT."""
    if not math.isfinite(float(noise_sd)) or noise_sd < 0.0:
        raise ValueError(f"noise_sd must be >= 0, got {noise_sd}")
    if not math.isfinite(float(z_shift_mm)):
        raise ValueError(f"z_shift_mm must be finite, got {z_shift_mm}")

    present_fdi, arch_jaw = _scenario_present_fdi(scenario)
    aff, shape = make_arch_grid(
        row_dir=row_dir,
        col_dir=col_dir,
        spacing=spacing,
        rotation_deg=rotation_deg,
        z_shift_mm=z_shift_mm,
    )

    z_curve = (
        z_shift_mm + 8.9 if arch_jaw == "upper"
        else z_shift_mm - 8.9 if arch_jaw == "lower"
        else float(z_shift_mm)
    )
    arch_model = HorseshoeArchModel(z_0=z_curve, c_z=0.0)
    ctrl_info = arch_model.sample_control_points(
        n_points=n_control_points,
        non_uniform=non_uniform_control_points,
        z_override=z_curve,
    )

    bone_raw = _rasterize_alveolar_bone(aff, shape, arch_model, arch_jaw, z_shift_mm)
    crown_raw = np.zeros(shape, dtype=bool)
    root_raw = np.zeros(shape, dtype=bool)

    gt_teeth: dict[int, dict[str, Any]] = {}
    for fdi in present_fdi:
        spec = _tooth_analytic_spec(fdi, arch_model, z_shift_mm)
        gt_teeth[fdi] = spec
        _rasterize_tooth_into_masks(aff, shape, spec, crown_raw, root_raw)

    teeth_raw = crown_raw | root_raw
    # Bone surrounds roots without overlapping teeth masks
    bone_only = bone_raw & (~teeth_raw)

    img = np.full(shape, BACKGROUND_VALUE, dtype=np.float32)
    img[bone_only] = BONE_VALUE
    img[root_raw] = ROOT_VALUE
    img[crown_raw] = CROWN_VALUE

    gt_fiducials: list[dict[str, Any]] = []
    for s_fid, buc_off, z_fid in fiducials:
        pt_arch, _, buc = arch_model.point_and_frame_at_s(float(s_fid))
        p_fid = np.array([pt_arch[0], pt_arch[1], float(z_fid) + float(z_shift_mm)], dtype=np.float64)
        p_fid = p_fid + float(buc_off) * buc
        sk, sj, si = _voxel_bbox_slices(
            aff,
            shape,
            p_fid - (fiducial_radius_mm + 0.5),
            p_fid + (fiducial_radius_mm + 0.5),
        )
        if sk.start < sk.stop and sj.start < sj.stop and si.start < si.stop:
            kk, jj, ii = np.meshgrid(
                np.arange(sk.start, sk.stop, dtype=np.float64),
                np.arange(sj.start, sj.stop, dtype=np.float64),
                np.arange(si.start, si.stop, dtype=np.float64),
                indexing="ij",
            )
            ijk1 = np.stack([ii.ravel(), jj.ravel(), kk.ravel(), np.ones(ii.size)], axis=0)
            xyz = (aff @ ijk1)[:3].T
            in_sphere = np.sum((xyz - p_fid[None, :]) ** 2, axis=1) <= (fiducial_radius_mm ** 2)
            sub_shape = (sk.stop - sk.start, sj.stop - sj.start, si.stop - si.start)
            sub_img = img[sk, sj, si]
            sub_img[in_sphere.reshape(sub_shape)] = FIDUCIAL_VALUE
        gt_fiducials.append(
            {
                "s_mm": float(s_fid),
                "buccal_offset_mm": float(buc_off),
                "z_mm": float(z_fid) + float(z_shift_mm),
                "point_lps": (float(p_fid[0]), float(p_fid[1]), float(p_fid[2])),
            }
        )

    if noise_sd > 0.0:
        img = img + np.random.default_rng(seed).normal(0.0, float(noise_sd), shape).astype(np.float32)

    sx, sy, sz = (float(v) for v in spacing)
    vol = Volume(
        data=img,
        affine=aff,
        spacing=(sx, sy, sz),
        series_uid=f"SYNTH-ARCH-{scenario}-{seed}",
        provenance={
            "synthetic": True,
            "scenario": scenario,
            "frame": "CBCT_LPS",
        },
    )
    teeth_lm = LabelMap.from_volume(teeth_raw, vol)
    bone_lm = LabelMap.from_volume(bone_only, vol)

    expected_domain = (
        tuple(sorted(UPPER_FDI_LR)) if arch_jaw == "upper"
        else tuple(sorted(LOWER_FDI_LR)) if arch_jaw == "lower"
        else PERMANENT_FDI_ALL
    )
    present_set = set(present_fdi)
    missing_all = tuple(sorted(f for f in expected_domain if f not in present_set))
    missing_implant_sites = tuple(f for f in missing_all if f not in THIRD_MOLAR_FDI)
    absent_third_molars = tuple(f for f in missing_all if f in THIRD_MOLAR_FDI)

    return {
        "scenario": scenario,
        "arch_jaw": arch_jaw,
        "frame": "CBCT_LPS",
        "volume": vol,
        "teeth_mask": teeth_lm,
        "bone_mask": bone_lm,
        "affine": aff,
        "shape": shape,
        "spacing": (sx, sy, sz),
        "z_shift_mm": float(z_shift_mm),
        "control_points_lps": ctrl_info["control_points_lps"],
        "gt_arch_length_mm": float(ctrl_info["gt_arch_length_mm"]),
        "gt_midline_s_mm": float(ctrl_info["gt_midline_s_mm"]),
        "gt_teeth": gt_teeth,
        "gt_present_fdi": present_fdi,
        "gt_missing_fdi": missing_all,
        "gt_missing_implant_sites": missing_implant_sites,
        "gt_absent_third_molars": absent_third_molars,
        "gt_fiducials": tuple(gt_fiducials),
    }


def write_arch_dicom_phantom(
    out_dir: str | Path,
    *,
    scenario: str = "missing_r46",
    spacing: tuple[float, float, float] = DEFAULT_SPACING,
    row_dir: tuple[float, float, float] = (1.0, 0.0, 0.0),
    col_dir: tuple[float, float, float] = (0.0, 1.0, 0.0),
    noise_sd: float = 20.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Write a synthetic curved dental arch CBCT DICOM series and return ground truth metadata."""
    gt = build_arch_phantom(
        scenario=scenario,
        spacing=spacing,
        row_dir=row_dir,
        col_dir=col_dir,
        noise_sd=noise_sd,
        seed=seed,
    )
    vol: Volume = gt["volume"]
    aff = vol.affine
    shape = vol.data.shape
    sx, sy, sz = vol.spacing
    r_dir = aff[:3, 0] / sx
    c_dir = aff[:3, 1] / sy
    img_i16 = np.clip(np.round(vol.data), -1024, 3000).astype(np.int16)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    series_uid, study_uid, for_uid = generate_uid(), generate_uid(), generate_uid()
    for k in range(shape[0]):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = Dataset()
        ds.file_meta = meta
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.PatientName = "SYNTHETIC^ARCH^PHANTOM"
        ds.PatientID = "IVN-SYNTH-ARCH-001"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = for_uid
        ds.SeriesDescription = "SYNTHETIC DENTAL ARCH PHANTOM - NOT PATIENT DATA"
        # Intentionally reversed InstanceNumber so load_series must sort by physical position
        ds.InstanceNumber = int(shape[0] - k)
        ds.ImageOrientationPatient = [
            float(r_dir[0]), float(r_dir[1]), float(r_dir[2]),
            float(c_dir[0]), float(c_dir[1]), float(c_dir[2]),
        ]
        ds.ImagePositionPatient = [float(v) for v in (aff @ np.array([0.0, 0.0, float(k), 1.0]))[:3]]
        ds.PixelSpacing = [sy, sx]
        ds.SliceThickness = sz
        ds.Rows, ds.Columns = shape[1], shape[2]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope = 1
        ds.RescaleIntercept = 0
        ds.PixelData = img_i16[k].tobytes()
        write_dicom(out / f"{uuid.uuid4().hex}.dcm", ds)

    return gt


def build_adversarial_arch_variant(kind: str, *, seed: int = 0) -> dict[str, Any]:
    """Build corrupt/adversarial dental arch inputs for fail-closed contract testing."""
    base = build_arch_phantom(scenario="missing_r46", seed=seed)
    vol: Volume = base["volume"]
    teeth_lm: LabelMap = base["teeth_mask"]
    ctrl: np.ndarray = base["control_points_lps"]

    if kind == "empty_teeth_mask":
        return {
            **base,
            "teeth_mask": LabelMap.from_volume(np.zeros_like(teeth_lm.data), vol),
        }
    if kind == "empty_bone_mask":
        return {
            **base,
            "bone_mask": LabelMap.from_volume(np.zeros_like(base["bone_mask"].data), vol),
        }
    if kind == "bare_ndarray_mask":
        return {
            **base,
            "teeth_mask": teeth_lm.data.copy(),
        }
    if kind == "mismatched_shape_mask":
        return {
            **base,
            "teeth_mask": LabelMap(teeth_lm.data[:-1].copy(), vol.affine.copy()),
        }
    if kind == "shifted_affine_mask":
        shifted = vol.affine.copy()
        shifted[0, 3] += 0.5 * vol.spacing[0]
        return {
            **base,
            "teeth_mask": LabelMap(teeth_lm.data.copy(), shifted),
        }
    if kind == "flipped_affine_mask":
        flipped = build_arch_phantom(
            scenario="missing_r46",
            row_dir=(-1.0, 0.0, 0.0),
            col_dir=(0.0, -1.0, 0.0),
            seed=seed,
        )
        return {
            **base,
            "teeth_mask": flipped["teeth_mask"],
        }
    if kind == "left_handed_volume":
        lh_aff = vol.affine.copy()
        lh_aff[:3, 0] = -lh_aff[:3, 0]
        lh_vol = Volume(
            data=vol.data.copy(),
            affine=lh_aff,
            spacing=vol.spacing,
            series_uid=vol.series_uid,
            provenance=dict(vol.provenance),
        )
        return {
            **base,
            "volume": lh_vol,
        }
    if kind == "out_of_fov_control_points":
        bad_ctrl = ctrl.copy()
        bad_ctrl[:, 0] += 150.0
        return {**base, "control_points_lps": bad_ctrl}
    if kind == "too_few_control_points":
        return {**base, "control_points_lps": ctrl[:2].copy()}
    if kind == "duplicate_control_points":
        dup = ctrl.copy()
        dup[4] = dup[3]
        return {**base, "control_points_lps": dup}
    if kind == "collinear_control_points":
        t = np.linspace(-25.0, 25.0, 9)
        collinear = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
        return {**base, "control_points_lps": collinear}
    if kind == "non_monotone_control_points":
        zigzag = ctrl.copy()
        zigzag[3], zigzag[6] = ctrl[6].copy(), ctrl[3].copy()
        return {**base, "control_points_lps": zigzag}
    if kind == "self_intersecting_control_points":
        # Crossing segments across anterior arch
        fig8 = np.array(
            [
                [-28.0, 20.0, 0.0],
                [-18.0, -10.0, 0.0],
                [18.0, -10.0, 0.0],
                [-10.0, -24.0, 0.0],
                [10.0, -24.0, 0.0],
                [28.0, 20.0, 0.0],
            ],
            dtype=np.float64,
        )
        return {**base, "control_points_lps": fig8}
    raise ValueError(f"Unknown adversarial arch variant: {kind!r}")
