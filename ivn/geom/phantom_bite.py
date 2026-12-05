"""Synthetic upper-lower dental arch + buccal bite-scan phantom in CBCT_LPS (mm).

100% SYNTHETIC — NOT patient data.

Canonical coordinate frame: ``CBCT_LPS`` (mm):
- ``+X`` = Patient Left, ``-X`` = Patient Right
- ``+Y`` = Posterior,    ``-Y`` = Anterior
- ``+Z`` = Superior,     ``-Z`` = Inferior

Geometry & Frame Algebra:
- **Upper arch IOS mesh** (maxillary, 12 asymmetric multi-cusp teeth by default):
  closed watertight 2-manifold teeth with outward normals, starting either in
  ``CBCT_LPS`` or in an independent ``IOS_UPPER`` frame via ``gt_T_upper_to_cbct``.
- **Lower arch IOS mesh** (mandibular, 11 asymmetric multi-cusp teeth by default
  with R46 missing, matching ImplantVN's canonical mandibular site): closed
  watertight 2-manifold teeth with outward normals, positioned in ground-truth
  occlusion with the upper arch in ``CBCT_LPS`` (exact analytic occlusal gap or
  penetration ``gt_occlusal_gap_mm`` at the primary occlusal stop on tooth 10,
  R36/R26) and transformed into an independent arbitrary ``IOS_LOWER`` frame via
  ``inv(gt_T_lower_to_cbct)``.
- **Buccal bite scan mesh**: open 2-manifold triangular surface patches sampled
  independently on the **analytic buccal surfaces** of BOTH upper and lower
  arches in occlusion (no shared vertex coordinates with the arch meshes!),
  transformed into an independent arbitrary ``IOS_BITE`` frame via
  ``inv(gt_T_bite_to_cbct)``.

Supports clean, noisy, partial-crop, and all 6 adversarial failure scenarios:
1. Single-arch-only bite scan (``"upper_only"`` / ``"lower_only"``)
2. Wrong-unit / isotropic scale distortion on lower or bite mesh
3. Chiral mirror reflection (``det = -1``) with outward normals preserved
4. Insufficient overlap / tiny buccal patch
5. Severe occlusal interpenetration (e.g. ``-4.0 mm``) or swapped-patient bite
6. Corrupt mesh helpers (NaN/Inf, empty, degenerate, non-manifold, bad index)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from ivn.frames import apply, assert_rigid

SUPPORTED_MESH_FORMATS = frozenset({"stl", "ply", "obj"})
PRIMARY_OCCLUSAL_STOP_TOOTH_ID: int = 10  # Left 1st molar (R36 / R26)

# Asymmetric parametric u-positions along arch from right 2nd molar to left 2nd molar.
_U_VALS: tuple[float, ...] = (
    -0.98, -0.81, -0.64, -0.47, -0.29, -0.10,
    0.10, 0.29, 0.47, 0.65, 0.82, 1.00,
)


@dataclass(frozen=True)
class _BiteToothSpec:
    tooth_id: int
    arch: str  # "upper" | "lower"
    u_param: float
    center_lps: np.ndarray
    axes_local_to_lps: np.ndarray  # 3x3 columns [buccal, mesiodistal, occlusal], det=+1
    semi_axes_mm: tuple[float, float, float]  # (rx_buccolingual, ry_mesiodistal, rz_occlusal)
    cusp_coeffs: tuple[float, float, float, float, float]  # (a1, a2, a3, a4, b_buccal)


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


def _make_rigid_matrix(
    rotation_deg: tuple[float, float, float],
    translation_mm: tuple[float, float, float],
    *,
    name: str,
) -> np.ndarray:
    for v in rotation_deg:
        if isinstance(v, (bool, np.bool_)) or not math.isfinite(float(v)):
            raise ValueError(f"{name} rotation_deg must contain finite floats, got {rotation_deg!r}")
    t_arr = np.asarray(translation_mm, dtype=np.float64)
    if t_arr.shape != (3,) or not np.all(np.isfinite(t_arr)):
        raise ValueError(f"{name} translation_mm must contain 3 finite floats, got {translation_mm!r}")
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _rotation_matrix_euler_xyz(rotation_deg)
    mat[:3, 3] = t_arr
    assert_rigid(mat, name=name)
    return mat


def _build_octahedron_sphere(subdivisions: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed 2-manifold unit sphere from an octahedron with exact poles (0, 0, +-1)."""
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
            [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
            [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
        ],
        dtype=np.int64,
    )

    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}
        vert_list = verts.tolist()
        new_faces: list[list[int]] = []

        def _midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in mid_cache:
                return mid_cache[key]
            pa = vert_list[a]
            pb = vert_list[b]
            pm = np.array(
                [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])],
                dtype=np.float64,
            )
            pm /= float(np.linalg.norm(pm))
            idx = len(vert_list)
            vert_list.append(pm.tolist())
            mid_cache[key] = idx
            return idx

        for i0, i1, i2 in faces:
            m01 = _midpoint(int(i0), int(i1))
            m12 = _midpoint(int(i1), int(i2))
            m20 = _midpoint(int(i2), int(i0))
            new_faces.extend(
                [
                    [int(i0), m01, m20],
                    [int(i1), m12, m01],
                    [int(i2), m20, m12],
                    [m01, m12, m20],
                ]
            )
        verts = np.asarray(vert_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int64)

    # Guarantee strictly outward winding
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    centers = (v0 + v1 + v2) / 3.0
    cross = np.cross(v1 - v0, v2 - v0)
    flip = np.sum(cross * centers, axis=1) < 0.0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return verts, faces


def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals in pure numpy."""
    normals = np.zeros_like(vertices, dtype=np.float64)
    if len(faces) == 0 or len(vertices) == 0:
        return normals
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], face_n)
    np.add.at(normals, faces[:, 1], face_n)
    np.add.at(normals, faces[:, 2], face_n)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = norms[:, 0] > 1e-12
    normals[safe] /= norms[safe]
    return normals


def _lower_arch_centerline(u: float) -> tuple[np.ndarray, np.ndarray]:
    """Asymmetric mandibular arch centerline & unit mesiodistal tangent in CBCT_LPS (mm)."""
    angle = 1.48 * u
    x = 26.0 * math.sin(angle) + 1.25 * (u ** 2) + 0.65 * u
    y = -20.5 + 34.0 * (1.0 - math.cos(angle)) + 1.85 * u
    z = -17.5 + 1.15 * u + 0.95 * (u ** 2)

    dx = 26.0 * 1.48 * math.cos(angle) + 2.50 * u + 0.65
    dy = 34.0 * 1.48 * math.sin(angle) + 1.85
    dz = 1.15 + 1.90 * u
    tan = np.array([dx, dy, dz], dtype=np.float64)
    tan /= float(np.linalg.norm(tan))
    return np.array([x, y, z], dtype=np.float64), tan


def _upper_arch_centerline(u: float, *, arch_scale_xy: float = 1.0, arch_shift_y: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Asymmetric maxillary arch centerline (overjet wider/anterior) in CBCT_LPS (mm)."""
    angle = 1.48 * u
    x = arch_scale_xy * (28.0 * math.sin(angle) + 1.55 * (u ** 2) + 0.95 * u)
    y = arch_shift_y + arch_scale_xy * (-22.3 + 34.8 * (1.0 - math.cos(angle)) + 1.35 * u)
    z = -6.0 - 0.85 * u - 0.65 * (u ** 2)

    dx = arch_scale_xy * (28.0 * 1.48 * math.cos(angle) + 3.10 * u + 0.95)
    dy = arch_scale_xy * (34.8 * 1.48 * math.sin(angle) + 1.35)
    dz = -0.85 - 1.30 * u
    tan = np.array([dx, dy, dz], dtype=np.float64)
    tan /= float(np.linalg.norm(tan))
    return np.array([x, y, z], dtype=np.float64), tan


def _make_tooth_axes(
    center: np.ndarray,
    tangent: np.ndarray,
    occlusal_hint: np.ndarray,
    *,
    exact_occlusal: bool = False,
) -> np.ndarray:
    """Build right-handed local->LPS basis [buccal, mesiodistal, occlusal] with det=+1."""
    if exact_occlusal:
        occlusal = np.asarray(occlusal_hint, dtype=np.float64)
        occlusal /= float(np.linalg.norm(occlusal))
        tan_proj = tangent - float(np.dot(tangent, occlusal)) * occlusal
        tan_proj /= float(np.linalg.norm(tan_proj))
        buccal = np.cross(tan_proj, occlusal)
        buccal /= float(np.linalg.norm(buccal))
        if float(np.dot(buccal[:2], center[:2] - np.array([0.0, 2.0]))) < 0.0:
            buccal = -buccal
        mesiodistal = np.cross(occlusal, buccal)
        mesiodistal /= float(np.linalg.norm(mesiodistal))
    else:
        occ = np.asarray(occlusal_hint, dtype=np.float64)
        occ /= float(np.linalg.norm(occ))
        buccal = np.cross(tangent, occ)
        buccal /= float(np.linalg.norm(buccal))
        if float(np.dot(buccal[:2], center[:2] - np.array([0.0, 2.0]))) < 0.0:
            buccal = -buccal
        mesiodistal = np.cross(occ, buccal)
        mesiodistal /= float(np.linalg.norm(mesiodistal))
        occlusal = np.cross(buccal, mesiodistal)
        occlusal /= float(np.linalg.norm(occlusal))
    rot = np.column_stack([buccal, mesiodistal, occlusal])
    return rot


def _tooth_radial_scale(
    u_dir: np.ndarray,
    cusp_coeffs: tuple[float, float, float, float, float],
    *,
    is_stop_tooth: bool = False,
) -> np.ndarray:
    """Star-shaped radial modulation rho(u) breaking bilateral, flip, and rotational symmetry.

    Guarantees that on the primary occlusal stop tooth (``is_stop_tooth=True``),
    ``rho(u) * uz`` attains its strict global maximum ``1.0`` uniquely at the
    occlusal pole ``u = (0, 0, +1)`` so occlusal gap/penetration truth is exact.
    """
    ux = u_dir[..., 0]
    uy = u_dir[..., 1]
    uz = u_dir[..., 2]
    uz_pos = np.maximum(uz, 0.0)
    s_lat = ux * ux + uy * uy
    a1, a2, a3, a4, b_buc = cusp_coeffs

    # Asymmetric buccal cervical bulge (only active away from occlusal pole uz < 0.78)
    cervical_band = np.maximum(0.0, 0.78 - uz) / 0.78
    buccal_asym = b_buc * ux * (cervical_band ** 2) - 0.5 * b_buc * uy * (cervical_band ** 2)

    if is_stop_tooth:
        # Strict global maximum 1.0 uniquely at u=(0, 0, +1), strictly convex/dome drop-off
        dome_drop = -0.18 * s_lat * (uz_pos ** 2)
        asym = (
            0.05 * a1 * (ux ** 2 - uy ** 2) * (uz_pos ** 2)
            + 0.05 * a4 * ux * uy * (uz_pos ** 2)
            + a2 * ux * s_lat * (1.0 - uz_pos ** 2)
            + a3 * uy * s_lat * (1.0 - uz_pos ** 2)
        )
        return 1.0 + dome_drop + asym + buccal_asym

    cusp = (
        a1 * (ux ** 2 - uy ** 2) * (uz_pos ** 2)
        + a2 * ux * (uz_pos ** 2)
        + a3 * uy * (uz_pos ** 2)
        + a4 * ux * uy * uz_pos
    )
    fossa = -0.15 * (uz_pos ** 4)
    return 1.0 + cusp + fossa + buccal_asym


def _build_tooth_mesh(
    spec: _BiteToothSpec,
    unit_verts: np.ndarray,
    unit_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    is_stop = spec.tooth_id == PRIMARY_OCCLUSAL_STOP_TOOTH_ID
    rho = _tooth_radial_scale(unit_verts, spec.cusp_coeffs, is_stop_tooth=is_stop)
    rx, ry, rz = spec.semi_axes_mm
    local_pts = np.column_stack(
        [
            rx * rho * unit_verts[:, 0],
            ry * rho * unit_verts[:, 1],
            rz * rho * unit_verts[:, 2],
        ]
    )
    world_pts = spec.center_lps[None, :] + local_pts @ spec.axes_local_to_lps.T
    return world_pts, unit_faces.copy()


def _eval_tooth_point_lps(spec: _BiteToothSpec, local_dir: tuple[float, float, float]) -> np.ndarray:
    u = np.asarray(local_dir, dtype=np.float64)
    u = u / float(np.linalg.norm(u))
    is_stop = spec.tooth_id == PRIMARY_OCCLUSAL_STOP_TOOTH_ID
    rho = float(_tooth_radial_scale(u, spec.cusp_coeffs, is_stop_tooth=is_stop))
    rx, ry, rz = spec.semi_axes_mm
    p_local = np.array([rx * rho * u[0], ry * rho * u[1], rz * rho * u[2]], dtype=np.float64)
    return spec.center_lps + spec.axes_local_to_lps @ p_local


def _build_arch_pair_specs(
    *,
    occlusal_gap_mm: float,
    swapped_bite: bool = False,
    subdivisions: int = 2,
) -> tuple[list[_BiteToothSpec], list[_BiteToothSpec]]:
    """Construct upper & lower 12-tooth specs in CBCT_LPS with exact occlusal stop at tooth 10."""
    lower_semi_axes = (
        (3.8, 3.1, 3.8),  # 0: R47
        (4.0, 3.2, 3.9),  # 1: R46 (default missing tooth)
        (3.4, 2.7, 4.0),  # 2: R45
        (3.2, 2.5, 4.1),  # 3: R44
        (2.9, 2.4, 4.4),  # 4: R43
        (2.4, 2.1, 4.1),  # 5: R42-41
        (2.5, 2.2, 4.0),  # 6: R31-32
        (3.0, 2.5, 4.3),  # 7: R33
        (3.3, 2.6, 4.0),  # 8: R34
        (3.5, 2.8, 3.9),  # 9: R35
        (4.1, 3.3, 4.0),  # 10: R36 (PRIMARY OCCLUSAL STOP)
        (3.9, 3.1, 3.7),  # 11: R37
    )
    upper_semi_axes = (
        (4.2, 3.3, 4.0),  # 0: R17
        (4.4, 3.5, 4.2),  # 1: R16
        (3.7, 2.8, 4.1),  # 2: R15
        (3.5, 2.7, 4.2),  # 3: R14
        (3.2, 2.6, 4.6),  # 4: R13
        (2.8, 2.6, 4.4),  # 5: R12-11
        (2.9, 2.7, 4.3),  # 6: R21-22
        (3.3, 2.6, 4.5),  # 7: R23
        (3.6, 2.8, 4.1),  # 8: R24
        (3.8, 2.9, 4.0),  # 9: R25
        (4.3, 3.4, 4.1),  # 10: R26 (PRIMARY OCCLUSAL STOP)
        (4.1, 3.2, 3.8),  # 11: R27
    )
    lower_cusps = (
        (0.18, 0.11, -0.08, 0.12, 0.18),
        (0.20, -0.10, 0.09, -0.13, 0.16),
        (0.16, 0.13, 0.07, 0.11, 0.15),
        (0.15, 0.12, -0.09, -0.10, 0.14),
        (0.10, 0.16, 0.06, 0.12, 0.12),
        (0.08, 0.11, -0.06, -0.08, 0.10),
        (0.09, -0.13, 0.08, 0.11, 0.11),
        (0.12, -0.15, -0.07, -0.12, 0.13),
        (0.17, -0.12, 0.09, 0.12, 0.16),
        (0.19, 0.10, -0.10, -0.11, 0.17),
        (0.20, -0.11, 0.08, 0.14, 0.22),
        (0.19, 0.12, 0.10, -0.13, 0.19),
    )
    upper_cusps = (
        (-0.17, 0.14, 0.09, -0.11, 0.21),
        (-0.19, -0.12, -0.08, 0.13, 0.23),
        (-0.15, 0.11, 0.10, -0.12, 0.19),
        (-0.14, -0.13, 0.07, 0.10, 0.18),
        (-0.11, 0.15, -0.09, -0.11, 0.15),
        (-0.09, -0.10, 0.08, 0.09, 0.13),
        (-0.10, 0.12, -0.07, -0.12, 0.14),
        (-0.13, 0.14, 0.09, 0.11, 0.16),
        (-0.16, -0.11, -0.08, -0.13, 0.19),
        (-0.18, 0.13, 0.08, 0.12, 0.20),
        (-0.18, 0.10, -0.09, -0.13, 0.24),
        (-0.17, -0.14, -0.10, 0.12, 0.22),
    )

    arch_scale_xy = 1.24 if swapped_bite else 1.0
    arch_shift_y = -6.0 if swapped_bite else 0.0

    # Build lower teeth at occlusal_gap_mm = 0.0 first, then shift lower arch by (0, 0, -occlusal_gap_mm).
    lower_specs_base: list[_BiteToothSpec] = []
    for idx, u in enumerate(_U_VALS):
        center, tan = _lower_arch_centerline(u)
        if swapped_bite:
            center = np.array([center[0] * 1.22, center[1] * 1.18 - 6.0, center[2]], dtype=np.float64)
        is_stop = idx == PRIMARY_OCCLUSAL_STOP_TOOTH_ID
        occ_hint = np.array([0.0, 0.0, 1.0] if is_stop else [0.05 * math.sin(2.3 * u), 0.04 * u, 1.0])
        rot = _make_tooth_axes(center, tan, occ_hint, exact_occlusal=is_stop)
        semi = lower_semi_axes[idx]
        if swapped_bite:
            semi = (semi[0] * 1.15, semi[1] * 1.12, semi[2])
        lower_specs_base.append(
            _BiteToothSpec(
                tooth_id=idx,
                arch="lower",
                u_param=u,
                center_lps=center,
                axes_local_to_lps=rot,
                semi_axes_mm=semi,
                cusp_coeffs=lower_cusps[idx],
            )
        )

    # Compute exact z_max of each lower tooth at gap=0 so upper teeth maintain strict clearance >= 0.65 mm
    # everywhere except at PRIMARY_OCCLUSAL_STOP_TOOTH_ID where gap == 0.0 exactly.
    unit_v, _ = _build_octahedron_sphere(subdivisions=subdivisions)
    upper_specs: list[_BiteToothSpec] = []
    for idx, u in enumerate(_U_VALS):
        low_s = lower_specs_base[idx]
        # Top z of lower tooth in CBCT_LPS at gap=0
        low_pts_dummy, _ = _build_tooth_mesh(low_s, unit_v, np.empty((0, 3), dtype=np.int64))
        low_z_top = float(low_pts_dummy[:, 2].max())

        is_stop = idx == PRIMARY_OCCLUSAL_STOP_TOOTH_ID
        if is_stop:
            # Place upper stop tooth directly above lower stop pole with exact vertical axis (0, 0, -1)
            _, tan = _upper_arch_centerline(u, arch_scale_xy=arch_scale_xy, arch_shift_y=arch_shift_y)
            rot = _make_tooth_axes(low_s.center_lps, tan, np.array([0.0, 0.0, -1.0]), exact_occlusal=True)
            rz_upp = upper_semi_axes[idx][2]
            center = np.array(
                [low_s.center_lps[0], low_s.center_lps[1], low_z_top + rz_upp],
                dtype=np.float64,
            )
        else:
            center_xy, tan = _upper_arch_centerline(u, arch_scale_xy=arch_scale_xy, arch_shift_y=arch_shift_y)
            occ_hint = np.array([0.04 * math.cos(2.1 * u), -0.05 * u, -1.0], dtype=np.float64)
            rot = _make_tooth_axes(center_xy, tan, occ_hint, exact_occlusal=False)
            rz_upp = upper_semi_axes[idx][2]
            # Guarantee non-stop upper teeth sit >= 0.70 mm above lower teeth at gap=0
            # (varying slightly asymmetrically between right and left for realism).
            extra_gap = 0.75 + 0.15 * abs(u) + (0.12 if u < 0.0 else 0.0)
            temp_spec = _BiteToothSpec(
                tooth_id=idx,
                arch="upper",
                u_param=u,
                center_lps=np.array([center_xy[0], center_xy[1], 0.0], dtype=np.float64),
                axes_local_to_lps=rot,
                semi_axes_mm=upper_semi_axes[idx],
                cusp_coeffs=upper_cusps[idx],
            )
            upp_pts_dummy, _ = _build_tooth_mesh(temp_spec, unit_v, np.empty((0, 3), dtype=np.int64))
            upp_rel_z_min = float(upp_pts_dummy[:, 2].min())
            center = np.array(
                [center_xy[0], center_xy[1], low_z_top + extra_gap - upp_rel_z_min],
                dtype=np.float64,
            )

        semi_upp = upper_semi_axes[idx]
        if swapped_bite:
            semi_upp = (semi_upp[0] * 1.15, semi_upp[1] * 1.12, semi_upp[2])
        upper_specs.append(
            _BiteToothSpec(
                tooth_id=idx,
                arch="upper",
                u_param=u,
                center_lps=center,
                axes_local_to_lps=rot,
                semi_axes_mm=semi_upp,
                cusp_coeffs=upper_cusps[idx],
            )
        )

    # Shift the entire lower arch rigidly by -occlusal_gap_mm along Z
    shift = np.array([0.0, 0.0, -float(occlusal_gap_mm)], dtype=np.float64)
    lower_specs = [
        _BiteToothSpec(
            tooth_id=s.tooth_id,
            arch=s.arch,
            u_param=s.u_param,
            center_lps=s.center_lps + shift,
            axes_local_to_lps=s.axes_local_to_lps,
            semi_axes_mm=s.semi_axes_mm,
            cusp_coeffs=s.cusp_coeffs,
        )
        for s in lower_specs_base
    ]
    return upper_specs, lower_specs


def _build_arch_mesh(
    specs: list[_BiteToothSpec],
    subdivisions: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    unit_v, unit_f = _build_octahedron_sphere(subdivisions=subdivisions)
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_off = 0
    for spec in specs:
        tv, tf = _build_tooth_mesh(spec, unit_v, unit_f)
        verts_list.append(tv)
        faces_list.append(tf + v_off)
        v_off += len(tv)
    return np.vstack(verts_list).astype(np.float64), np.vstack(faces_list).astype(np.int64)


def _project_rays_to_tooth_mesh(
    center_lps: np.ndarray,
    dirs_lps: np.ndarray,
    tooth_verts: np.ndarray,
    tooth_faces: np.ndarray,
) -> np.ndarray:
    """Intersect outward rays ``center_lps + t * d`` with a closed star-shaped tooth mesh."""
    v0 = tooth_verts[tooth_faces[:, 0]]
    v1 = tooth_verts[tooth_faces[:, 1]]
    v2 = tooth_verts[tooth_faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    s = center_lps[None, :] - v0
    q = np.cross(s, e1)

    d_arr = np.atleast_2d(np.asarray(dirs_lps, dtype=np.float64))
    h = np.cross(d_arr[:, None, :], e2[None, :, :])
    a = np.einsum("kmj,mj->km", h, e1)
    valid_a = np.abs(a) > 1e-12
    safe_a = np.where(valid_a, a, 1.0)
    inv_a = np.where(valid_a, 1.0 / safe_a, 0.0)

    u = inv_a * np.einsum("kmj,mj->km", h, s)
    v = inv_a * np.einsum("kj,mj->km", d_arr, q)
    t = inv_a * np.einsum("mj,mj->m", e2, q)[None, :]

    tol = 1e-7
    hit_mask = valid_a & (t > 0.0) & (u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol)
    out = np.empty_like(d_arr)
    for k in range(len(d_arr)):
        hits = np.flatnonzero(hit_mask[k])
        if hits.size > 0:
            best_m = int(hits[int(np.argmin(t[k, hits]))])
        else:
            pos = np.flatnonzero(valid_a[k] & (t[k] > 0.0))
            if pos.size == 0:
                raise RuntimeError("Ray missed closed tooth mesh unexpectedly")
            viol = (
                np.maximum(0.0, -u[k, pos])
                + np.maximum(0.0, -v[k, pos])
                + np.maximum(0.0, u[k, pos] + v[k, pos] - 1.0)
            )
            best_m = int(pos[int(np.argmin(viol))])
        out[k] = center_lps + float(t[k, best_m]) * d_arr[k]
    return out


def _build_buccal_patch_for_tooth(
    spec: _BiteToothSpec,
    unit_verts: np.ndarray,
    unit_faces: np.ndarray,
    *,
    theta_range: tuple[float, float],
    phi_range: tuple[float, float],
    n_theta: int,
    n_phi: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample an independent open 2-manifold buccal patch directly on the triangulated tooth surface.

    Projects curvilinear ``(theta, phi)`` rays onto the tooth's triangulated mesh so clean
    buccal vertices have zero chordal bias relative to the arch surface while sharing zero
    vertex coordinates with the arch mesh.
    """
    thetas = np.linspace(theta_range[0], theta_range[1], n_theta, dtype=np.float64)
    phis = np.linspace(phi_range[0], phi_range[1], n_phi, dtype=np.float64)
    gg_phi, gg_theta = np.meshgrid(phis, thetas, indexing="ij")

    cos_p = np.cos(gg_phi)
    ux = cos_p * np.cos(gg_theta)
    uy = cos_p * np.sin(gg_theta)
    uz = np.sin(gg_phi)
    u_grid = np.stack([ux, uy, uz], axis=-1).reshape(-1, 3)

    tooth_v, tooth_f = _build_tooth_mesh(spec, unit_verts, unit_faces)
    dirs_lps = u_grid @ spec.axes_local_to_lps.T
    world_pts = _project_rays_to_tooth_mesh(spec.center_lps, dirs_lps, tooth_v, tooth_f)

    faces_list: list[list[int]] = []
    for p_idx in range(n_phi - 1):
        for t_idx in range(n_theta - 1):
            a = p_idx * n_theta + t_idx
            b = a + 1
            c = (p_idx + 1) * n_theta + t_idx + 1
            d = (p_idx + 1) * n_theta + t_idx
            # Orientation: (theta x phi) points outward (+buccal)
            faces_list.append([a, b, c])
            faces_list.append([a, c, d])

    faces = np.asarray(faces_list, dtype=np.int64)
    # Enforce outward orientation matching radial direction from tooth center
    v0, v1, v2 = world_pts[faces[:, 0]], world_pts[faces[:, 1]], world_pts[faces[:, 2]]
    tri_centers = (v0 + v1 + v2) / 3.0 - spec.center_lps[None, :]
    tri_normals = np.cross(v1 - v0, v2 - v0)
    flip = np.sum(tri_normals * tri_centers, axis=1) < 0.0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return world_pts, faces


def _select_bite_tooth_ids(bite_crop_mode: str) -> tuple[int, ...]:
    if bite_crop_mode == "bilateral":
        return (0, 1, 2, 3, 4, 7, 8, 9, 10, 11)
    if bite_crop_mode == "unilateral":
        # Ipsilateral left quadrant containing primary occlusal stop tooth 10 (R36/R26)
        return (7, 8, 9, 10, 11)
    if bite_crop_mode == "tiny_patch":
        return (2, 3, 4)
    raise ValueError(
        f"Unsupported bite_crop_mode={bite_crop_mode!r}; expected 'bilateral', 'unilateral', or 'tiny_patch'"
    )


def _build_bite_scan_mesh(
    upper_specs: list[_BiteToothSpec],
    lower_specs: list[_BiteToothSpec],
    *,
    bite_arch_mode: str,
    bite_crop_mode: str,
    subdivisions: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[_BiteToothSpec]]:
    if bite_arch_mode not in ("both", "upper_only", "lower_only"):
        raise ValueError(
            f"Unsupported bite_arch_mode={bite_arch_mode!r}; expected 'both', 'upper_only', or 'lower_only'"
        )
    target_ids = set(_select_bite_tooth_ids(bite_crop_mode))

    if bite_crop_mode == "tiny_patch":
        # Thin buccal strip across 3 adjacent teeth (~19.5 mm extent -> passes unit bounds
        # [15, 200] mm, yet captures < 2% of each arch and must fail insufficient-overlap gates).
        theta_range = (-0.10, 0.10)
        phi_range = (-0.45, 0.45)
        n_theta, n_phi = 3, 4
    else:
        theta_range = (-1.05, 1.15)
        phi_range = (-0.68, 0.78)
        n_theta, n_phi = 11, 9

    selected_specs: list[_BiteToothSpec] = []
    if bite_arch_mode in ("both", "upper_only"):
        selected_specs.extend(s for s in upper_specs if s.tooth_id in target_ids)
    if bite_arch_mode in ("both", "lower_only"):
        selected_specs.extend(s for s in lower_specs if s.tooth_id in target_ids)

    if not selected_specs:
        raise ValueError("Bite scan selection produced 0 teeth")

    unit_v, unit_f = _build_octahedron_sphere(subdivisions=subdivisions)
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_off = 0
    for spec in selected_specs:
        pv, pf = _build_buccal_patch_for_tooth(
            spec,
            unit_v,
            unit_f,
            theta_range=theta_range,
            phi_range=phi_range,
            n_theta=n_theta,
            n_phi=n_phi,
        )
        verts_list.append(pv)
        faces_list.append(pf + v_off)
        v_off += len(pv)

    return np.vstack(verts_list).astype(np.float64), np.vstack(faces_list).astype(np.int64), selected_specs


def _select_eval_points(
    lower_specs: list[_BiteToothSpec],
    bite_specs: list[_BiteToothSpec],
) -> tuple[np.ndarray, np.ndarray]:
    """Select noiseless analytic held-out landmarks on lower arch and bite scan."""
    lower_dirs = [
        (0.85, 0.20, 0.48),
        (-0.82, -0.18, 0.54),
        (0.45, -0.78, 0.43),
        (-0.40, 0.80, 0.45),
        (0.70, -0.45, -0.30),
    ]
    n_low = len(lower_specs)
    low_indices = sorted({int(round(i * (n_low - 1) / 4.0)) for i in range(min(5, n_low))})
    low_pts = np.asarray(
        [_eval_tooth_point_lps(lower_specs[ti], lower_dirs[k % len(lower_dirs)]) for k, ti in enumerate(low_indices)],
        dtype=np.float64,
    )

    # Buccal points inside the bite scan sector (theta in [-0.6, 0.6], phi in [-0.4, 0.5])
    bite_dirs = [
        (0.95, 0.15, 0.25),
        (0.92, -0.25, -0.22),
        (0.90, 0.30, -0.18),
        (0.93, -0.15, 0.32),
        (0.96, 0.05, -0.24),
    ]
    n_bite = len(bite_specs)
    if n_bite >= 4:
        b_indices = sorted({int(round(i * (n_bite - 1) / 4.0)) for i in range(min(5, n_bite))})
        bite_pts = np.asarray(
            [_eval_tooth_point_lps(bite_specs[ti], bite_dirs[k % len(bite_dirs)]) for k, ti in enumerate(b_indices)],
            dtype=np.float64,
        )
    else:
        bite_pts = np.asarray(
            [_eval_tooth_point_lps(bite_specs[k % n_bite], bite_dirs[k % len(bite_dirs)]) for k in range(4)],
            dtype=np.float64,
        )
    return low_pts, bite_pts


def _fmt_coord(val: float) -> str:
    clean = 0.0 if abs(val) < 1e-12 else float(val)
    text = f"{clean:.9f}"
    return "0.000000000" if text == "-0.000000000" else text


def _write_mesh_file(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    fmt: str,
    name: str,
) -> None:
    if fmt == "stl":
        lines = [f"solid {name}"]
        for i0, i1, i2 in faces:
            p0, p1, p2 = vertices[int(i0)], vertices[int(i1)], vertices[int(i2)]
            n = np.cross(p1 - p0, p2 - p0)
            norm = float(np.linalg.norm(n))
            if norm > 0.0:
                n = n / norm
            lines.append(f"  facet normal {_fmt_coord(n[0])} {_fmt_coord(n[1])} {_fmt_coord(n[2])}")
            lines.append("    outer loop")
            for p in (p0, p1, p2):
                lines.append(f"      vertex {_fmt_coord(p[0])} {_fmt_coord(p[1])} {_fmt_coord(p[2])}")
            lines.append("    endloop")
            lines.append("  endfacet")
        lines.append(f"endsolid {name}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    if fmt == "ply":
        lines = [
            "ply",
            "format ascii 1.0",
            f"comment 100% SYNTHETIC {name} - NOT patient data",
            f"element vertex {len(vertices)}",
            "property double x",
            "property double y",
            "property double z",
            f"element face {len(faces)}",
            "property list uchar int vertex_indices",
            "end_header",
        ]
        for v in vertices:
            lines.append(f"{_fmt_coord(v[0])} {_fmt_coord(v[1])} {_fmt_coord(v[2])}")
        for i0, i1, i2 in faces:
            lines.append(f"3 {int(i0)} {int(i1)} {int(i2)}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    if fmt == "obj":
        lines = [f"# 100% SYNTHETIC {name} - NOT patient data", f"o {name}"]
        for v in vertices:
            lines.append(f"v {_fmt_coord(v[0])} {_fmt_coord(v[1])} {_fmt_coord(v[2])}")
        for i0, i1, i2 in faces:
            lines.append(f"f {int(i0) + 1} {int(i1) + 1} {int(i2) + 1}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    raise ValueError(f"Unsupported mesh format {fmt!r}; expected one of {sorted(SUPPORTED_MESH_FORMATS)}")


def make_bite_phantom(
    out_dir: str | Path | None = None,
    *,
    upper_rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    upper_translation_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    lower_rotation_deg: tuple[float, float, float] = (34.0, -22.0, 118.0),
    lower_translation_mm: tuple[float, float, float] = (28.0, -19.0, 14.5),
    bite_rotation_deg: tuple[float, float, float] = (-41.0, 29.0, -67.0),
    bite_translation_mm: tuple[float, float, float] = (-22.0, 31.0, -16.0),
    occlusal_gap_mm: float = 0.25,
    bite_noise_sd_mm: float = 0.0,
    arch_noise_sd_mm: float = 0.0,
    bite_arch_mode: str = "both",
    bite_crop_mode: str = "bilateral",
    lower_scale_factor: float = 1.0,
    bite_scale_factor: float = 1.0,
    reflect_lower: bool = False,
    reflect_bite: bool = False,
    swapped_bite: bool = False,
    missing_upper_teeth: tuple[int, ...] = (),
    missing_lower_teeth: tuple[int, ...] = (1,),
    subdivisions: int = 2,
    fmt: str = "ply",
    seed: int = 0,
) -> dict[str, Any]:
    """Create a synthetic upper-arch, lower-arch, and buccal bite-scan phantom in ``CBCT_LPS`` (mm).

    Frame algebra:
    - ``upper_cbct_vertices`` and ``lower_cbct_vertices_gt`` are in ``CBCT_LPS`` (mm)
      at exact occlusal relationship ``gt_occlusal_gap_mm`` (measured at tooth 10).
    - ``upper_ios_vertices = apply(inv(gt_T_upper_to_cbct), upper_cbct_vertices)``
      (when ``upper_rotation_deg==(0,0,0)`` and ``upper_translation_mm==(0,0,0)``,
      ``gt_T_upper_to_cbct == I_4`` and ``upper_ios_vertices == upper_cbct_vertices``).
    - ``lower_ios_vertices`` is in ``IOS_LOWER`` (``inv(gt_T_lower_to_cbct)`` applied,
      plus optional ``reflect_lower`` / ``lower_scale_factor``).
    - ``bite_ios_vertices`` is in ``IOS_BITE`` (``inv(gt_T_bite_to_cbct)`` applied,
      plus optional ``bite_noise_sd_mm``, ``reflect_bite`` / ``bite_scale_factor``).
    """
    for val_name, val in (
        ("occlusal_gap_mm", occlusal_gap_mm),
        ("bite_noise_sd_mm", bite_noise_sd_mm),
        ("arch_noise_sd_mm", arch_noise_sd_mm),
        ("lower_scale_factor", lower_scale_factor),
        ("bite_scale_factor", bite_scale_factor),
    ):
        if isinstance(val, (bool, np.bool_)) or not math.isfinite(float(val)):
            raise ValueError(f"{val_name} must be a finite float (not bool), got {val!r}")
    if float(bite_noise_sd_mm) < 0.0:
        raise ValueError(f"bite_noise_sd_mm must be >= 0, got {bite_noise_sd_mm!r}")
    if float(arch_noise_sd_mm) < 0.0:
        raise ValueError(f"arch_noise_sd_mm must be >= 0, got {arch_noise_sd_mm!r}")
    if float(lower_scale_factor) <= 0.0:
        raise ValueError(f"lower_scale_factor must be > 0, got {lower_scale_factor!r}")
    if float(bite_scale_factor) <= 0.0:
        raise ValueError(f"bite_scale_factor must be > 0, got {bite_scale_factor!r}")
    if float(occlusal_gap_mm) <= -5.5:
        raise ValueError(f"occlusal_gap_mm={occlusal_gap_mm} must be > -5.5 mm")

    valid_ids = set(range(len(_U_VALS)))
    miss_u = {int(t) for t in missing_upper_teeth}
    miss_l = {int(t) for t in missing_lower_teeth}
    if miss_u - valid_ids:
        raise ValueError(f"Invalid missing_upper_teeth: {sorted(miss_u - valid_ids)}")
    if miss_l - valid_ids:
        raise ValueError(f"Invalid missing_lower_teeth: {sorted(miss_l - valid_ids)}")
    if PRIMARY_OCCLUSAL_STOP_TOOTH_ID in miss_u or PRIMARY_OCCLUSAL_STOP_TOOTH_ID in miss_l:
        raise ValueError(
            f"Primary occlusal stop tooth {PRIMARY_OCCLUSAL_STOP_TOOTH_ID} must remain present"
        )

    all_upper_specs, all_lower_specs = _build_arch_pair_specs(
        occlusal_gap_mm=float(occlusal_gap_mm),
        swapped_bite=False,
        subdivisions=subdivisions,
    )
    upper_specs = [s for s in all_upper_specs if s.tooth_id not in miss_u]
    lower_specs = [s for s in all_lower_specs if s.tooth_id not in miss_l]
    if not upper_specs or not lower_specs:
        raise ValueError("Both upper and lower arches must retain at least 1 tooth")

    upper_cbct_clean, upper_faces = _build_arch_mesh(upper_specs, subdivisions=subdivisions)
    lower_cbct_clean, lower_faces = _build_arch_mesh(lower_specs, subdivisions=subdivisions)
    lower_cbct_faces = lower_faces.copy()

    if swapped_bite:
        swap_u_all, swap_l_all = _build_arch_pair_specs(
            occlusal_gap_mm=0.25,
            swapped_bite=True,
            subdivisions=subdivisions,
        )
        swap_u = [s for s in swap_u_all if s.tooth_id not in miss_u]
        swap_l = [s for s in swap_l_all if s.tooth_id not in miss_l]
        bite_cbct_clean, bite_faces, bite_specs = _build_bite_scan_mesh(
            swap_u,
            swap_l,
            bite_arch_mode=bite_arch_mode,
            bite_crop_mode=bite_crop_mode,
            subdivisions=subdivisions,
        )
    else:
        bite_cbct_clean, bite_faces, bite_specs = _build_bite_scan_mesh(
            upper_specs,
            lower_specs,
            bite_arch_mode=bite_arch_mode,
            bite_crop_mode=bite_crop_mode,
            subdivisions=subdivisions,
        )

    gt_T_upper_to_cbct = _make_rigid_matrix(upper_rotation_deg, upper_translation_mm, name="gt_T_upper_to_cbct")
    gt_T_lower_to_cbct = _make_rigid_matrix(lower_rotation_deg, lower_translation_mm, name="gt_T_lower_to_cbct")
    gt_T_bite_to_cbct = _make_rigid_matrix(bite_rotation_deg, bite_translation_mm, name="gt_T_bite_to_cbct")

    inv_u = np.linalg.inv(gt_T_upper_to_cbct)
    inv_l = np.linalg.inv(gt_T_lower_to_cbct)
    inv_b = np.linalg.inv(gt_T_bite_to_cbct)
    assert_rigid(inv_u, name="inv_T_upper")
    assert_rigid(inv_l, name="inv_T_lower")
    assert_rigid(inv_b, name="inv_T_bite")

    rng = np.random.default_rng(int(seed))

    # Optional surface noise along outward normals (keeps mesh_qc clean)
    if float(arch_noise_sd_mm) > 0.0:
        un = _compute_vertex_normals(upper_cbct_clean, upper_faces)
        ln = _compute_vertex_normals(lower_cbct_clean, lower_faces)
        upper_cbct = upper_cbct_clean + rng.normal(0.0, float(arch_noise_sd_mm), size=(len(upper_cbct_clean), 1)) * un
        lower_cbct_gt = lower_cbct_clean + rng.normal(0.0, float(arch_noise_sd_mm), size=(len(lower_cbct_clean), 1)) * ln
    else:
        upper_cbct = upper_cbct_clean.copy()
        lower_cbct_gt = lower_cbct_clean.copy()

    if float(bite_noise_sd_mm) > 0.0:
        bn = _compute_vertex_normals(bite_cbct_clean, bite_faces)
        bite_cbct_gt = bite_cbct_clean + rng.normal(0.0, float(bite_noise_sd_mm), size=(len(bite_cbct_clean), 1)) * bn
    else:
        bite_cbct_gt = bite_cbct_clean.copy()

    upper_ios = apply(inv_u, upper_cbct)
    lower_ios = apply(inv_l, lower_cbct_gt)
    bite_ios = apply(inv_b, bite_cbct_gt)

    eval_lower_cbct, eval_bite_cbct = _select_eval_points(lower_specs, bite_specs)
    eval_lower_ios = apply(inv_l, eval_lower_cbct)
    eval_bite_ios = apply(inv_b, eval_bite_cbct)

    bite_cbct_faces = bite_faces.copy()

    if reflect_lower:
        mirror = np.array([-1.0, 1.0, 1.0], dtype=np.float64)
        lower_ios = lower_ios * mirror
        eval_lower_ios = eval_lower_ios * mirror
        # Flip face winding so outward normals stay outward -> chiral reflection cannot be fixed by sign flip
        lower_faces = lower_faces[:, [0, 2, 1]]

    if reflect_bite:
        mirror = np.array([-1.0, 1.0, 1.0], dtype=np.float64)
        bite_ios = bite_ios * mirror
        eval_bite_ios = eval_bite_ios * mirror
        bite_faces = bite_faces[:, [0, 2, 1]]

    if float(lower_scale_factor) != 1.0:
        sf_l = float(lower_scale_factor)
        lower_ios = lower_ios * sf_l
        eval_lower_ios = eval_lower_ios * sf_l

    if float(bite_scale_factor) != 1.0:
        sf_b = float(bite_scale_factor)
        bite_ios = bite_ios * sf_b
        eval_bite_ios = eval_bite_ios * sf_b

    upper_ios_faces = upper_faces.copy()

    mesh_paths: dict[str, Path | None] = {
        "upper_path": None,
        "lower_path": None,
        "bite_path": None,
    }
    if out_dir is not None:
        ext = str(fmt).strip().lower().lstrip(".")
        if ext not in SUPPORTED_MESH_FORMATS:
            raise ValueError(f"Unsupported mesh format {fmt!r}; expected one of {sorted(SUPPORTED_MESH_FORMATS)}")
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        for key, fname, v_arr, f_arr in (
            ("upper_path", f"upper_ios.{ext}", upper_ios, upper_ios_faces),
            ("lower_path", f"lower_ios.{ext}", lower_ios, lower_faces),
            ("bite_path", f"bite_ios.{ext}", bite_ios, bite_faces),
        ):
            p_file = out_path / fname
            _write_mesh_file(p_file, v_arr, f_arr, fmt=ext, name=key.replace("_path", ""))
            mesh_paths[key] = p_file

    # Exact primary occlusal stop coordinates in CBCT_LPS
    stop_low_spec = next(s for s in lower_specs if s.tooth_id == PRIMARY_OCCLUSAL_STOP_TOOTH_ID)
    stop_upp_spec = next(s for s in upper_specs if s.tooth_id == PRIMARY_OCCLUSAL_STOP_TOOTH_ID)
    stop_low_pt = _eval_tooth_point_lps(stop_low_spec, (0.0, 0.0, 1.0))
    stop_upp_pt = _eval_tooth_point_lps(stop_upp_spec, (0.0, 0.0, 1.0))

    return {
        "frame": "CBCT_LPS",
        "upper_cbct_vertices": upper_cbct,
        "upper_cbct_faces": upper_faces,
        "upper_ios_vertices": upper_ios,
        "upper_ios_faces": upper_ios_faces,
        "gt_T_upper_to_cbct": gt_T_upper_to_cbct,
        "lower_cbct_vertices_gt": lower_cbct_gt,
        "lower_cbct_faces": lower_cbct_faces,
        "lower_ios_vertices": lower_ios,
        "lower_ios_faces": lower_faces,
        "gt_T_lower_to_cbct": gt_T_lower_to_cbct,
        "bite_cbct_vertices_gt": bite_cbct_gt,
        "bite_cbct_faces": bite_cbct_faces,
        "bite_ios_vertices": bite_ios,
        "bite_ios_faces": bite_faces,
        "gt_T_bite_to_cbct": gt_T_bite_to_cbct,
        "eval_points_lower_ios": eval_lower_ios,
        "eval_points_lower_cbct": eval_lower_cbct,
        "eval_points_bite_ios": eval_bite_ios,
        "eval_points_bite_cbct": eval_bite_cbct,
        "gt_occlusal_gap_mm": float(occlusal_gap_mm),
        "gt_interpenetration_mm": float(max(0.0, -float(occlusal_gap_mm))),
        "gt_occlusal_stop_lower_lps": stop_low_pt,
        "gt_occlusal_stop_upper_lps": stop_upp_pt,
        "upper_tooth_count": len(upper_specs),
        "lower_tooth_count": len(lower_specs),
        "bite_patch_count": len(bite_specs),
        "upper_path": mesh_paths["upper_path"],
        "lower_path": mesh_paths["lower_path"],
        "bite_path": mesh_paths["bite_path"],
        "params": {
            "frame": "CBCT_LPS",
            "occlusal_gap_mm": float(occlusal_gap_mm),
            "bite_noise_sd_mm": float(bite_noise_sd_mm),
            "arch_noise_sd_mm": float(arch_noise_sd_mm),
            "bite_arch_mode": bite_arch_mode,
            "bite_crop_mode": bite_crop_mode,
            "lower_scale_factor": float(lower_scale_factor),
            "bite_scale_factor": float(bite_scale_factor),
            "reflect_lower": bool(reflect_lower),
            "reflect_bite": bool(reflect_bite),
            "swapped_bite": bool(swapped_bite),
            "chirality_det_lower": -1.0 if reflect_lower else 1.0,
            "chirality_det_bite": -1.0 if reflect_bite else 1.0,
            "missing_upper_teeth": tuple(sorted(miss_u)),
            "missing_lower_teeth": tuple(sorted(miss_l)),
            "subdivisions": int(subdivisions),
            "seed": int(seed),
        },
    }


def make_clean_bite_phantom(
    out_dir: str | Path | None = None,
    *,
    occlusal_gap_mm: float = 0.25,
    upper_rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    upper_translation_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    lower_rotation_deg: tuple[float, float, float] = (34.0, -22.0, 118.0),
    lower_translation_mm: tuple[float, float, float] = (28.0, -19.0, 14.5),
    bite_rotation_deg: tuple[float, float, float] = (-41.0, 29.0, -67.0),
    bite_translation_mm: tuple[float, float, float] = (-22.0, 31.0, -16.0),
    fmt: str = "ply",
    seed: int = 0,
) -> dict[str, Any]:
    """Convenience constructor for a noiseless clean-occlusion bilateral bite phantom."""
    return make_bite_phantom(
        out_dir=out_dir,
        upper_rotation_deg=upper_rotation_deg,
        upper_translation_mm=upper_translation_mm,
        lower_rotation_deg=lower_rotation_deg,
        lower_translation_mm=lower_translation_mm,
        bite_rotation_deg=bite_rotation_deg,
        bite_translation_mm=bite_translation_mm,
        occlusal_gap_mm=occlusal_gap_mm,
        bite_noise_sd_mm=0.0,
        arch_noise_sd_mm=0.0,
        bite_arch_mode="both",
        bite_crop_mode="bilateral",
        fmt=fmt,
        seed=seed,
    )


def make_noisy_bite_phantom(
    out_dir: str | Path | None = None,
    *,
    bite_noise_sd_mm: float = 0.15,
    arch_noise_sd_mm: float = 0.03,
    bite_crop_mode: str = "bilateral",
    occlusal_gap_mm: float = 0.25,
    fmt: str = "ply",
    seed: int = 0,
) -> dict[str, Any]:
    """Convenience constructor for a realistic noisy buccal bite-scan phantom."""
    return make_bite_phantom(
        out_dir=out_dir,
        occlusal_gap_mm=occlusal_gap_mm,
        bite_noise_sd_mm=bite_noise_sd_mm,
        arch_noise_sd_mm=arch_noise_sd_mm,
        bite_arch_mode="both",
        bite_crop_mode=bite_crop_mode,
        fmt=fmt,
        seed=seed,
    )


def make_corrupt_mesh_variant(
    vertices: np.ndarray,
    faces: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce deterministic corrupt mesh variants for fail-closed contract testing."""
    v = np.asarray(vertices, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64).copy()
    if mode == "nan":
        v[0, 0] = float("nan")
        return v, f
    if mode == "inf":
        v[0, 1] = float("inf")
        return v, f
    if mode == "empty":
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    if mode == "bad_face_index":
        f[0, 0] = len(v) + 5
        return v, f
    if mode == "degenerate":
        # Add one zero-area collinear triangle using an existing vertex and midpoint
        mid = 0.5 * (v[int(f[0, 0])] + v[int(f[0, 1])])
        v_deg = np.vstack([v, mid])
        deg_idx = len(v)
        f_deg = np.vstack([f, np.array([[int(f[0, 0]), int(f[0, 1]), deg_idx]], dtype=np.int64)])
        return v_deg, f_deg
    if mode == "non_manifold":
        # Attach two extra triangles along edge (f[0, 0], f[0, 1]) so >= 3 triangles share it
        # even if (f[0, 0], f[0, 1]) is a boundary edge of an open bite patch.
        base = v[int(f[0, 2])]
        extra_v1 = base + np.array([0.0, 0.0, 2.0], dtype=np.float64)
        extra_v2 = base + np.array([0.0, 2.0, 0.0], dtype=np.float64)
        v_nm = np.vstack([v, extra_v1, extra_v2])
        idx1 = len(v)
        idx2 = len(v) + 1
        extra_faces = np.array(
            [[int(f[0, 0]), int(f[0, 1]), idx1], [int(f[0, 0]), int(f[0, 1]), idx2]],
            dtype=np.int64,
        )
        f_nm = np.vstack([f, extra_faces])
        return v_nm, f_nm
    raise ValueError(f"Unknown corrupt mesh mode: {mode!r}")


def make_adversarial_bite_phantom(
    scenario: str,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Construct one of the 6 adversarial fail-closed bite-registration test phantoms.

    Supported scenarios:
    - ``"upper_only_bite"`` / ``"lower_only_bite"``: single-arch-only bite scan
    - ``"scale_lower_1.15"`` / ``"scale_lower_0.85"`` / ``"unit_lower_meters"`` / ``"unit_lower_microns"``
    - ``"scale_bite_1.15"`` / ``"scale_bite_0.85"`` / ``"unit_bite_meters"``
    - ``"reflect_lower"`` / ``"reflect_bite"``: chiral left-handed mirror mesh (det=-1)
    - ``"insufficient_overlap"``: tiny single-tooth buccal bite patch
    - ``"severe_interpenetration"``: lower jaw shifted 4.0 mm into upper jaw
    - ``"swapped_bite"``: bite scan captured from a different patient anatomy
    - ``"corrupt_nan"`` / ``"corrupt_inf"`` / ``"corrupt_empty"`` / ``"corrupt_degenerate"`` / ``"corrupt_non_manifold"``
    """
    if scenario == "upper_only_bite":
        return make_bite_phantom(bite_arch_mode="upper_only", seed=seed)
    if scenario == "lower_only_bite":
        return make_bite_phantom(bite_arch_mode="lower_only", seed=seed)
    if scenario == "scale_lower_1.15":
        return make_bite_phantom(lower_scale_factor=1.15, seed=seed)
    if scenario == "scale_lower_0.85":
        return make_bite_phantom(lower_scale_factor=0.85, seed=seed)
    if scenario == "unit_lower_meters":
        return make_bite_phantom(lower_scale_factor=0.001, seed=seed)
    if scenario == "unit_lower_microns":
        return make_bite_phantom(lower_scale_factor=1000.0, seed=seed)
    if scenario == "scale_bite_1.15":
        return make_bite_phantom(bite_scale_factor=1.15, seed=seed)
    if scenario == "scale_bite_0.85":
        return make_bite_phantom(bite_scale_factor=0.85, seed=seed)
    if scenario == "unit_bite_meters":
        return make_bite_phantom(bite_scale_factor=0.001, seed=seed)
    if scenario == "reflect_lower":
        return make_bite_phantom(reflect_lower=True, seed=seed)
    if scenario == "reflect_bite":
        return make_bite_phantom(reflect_bite=True, seed=seed)
    if scenario == "insufficient_overlap":
        return make_bite_phantom(bite_crop_mode="tiny_patch", seed=seed)
    if scenario == "severe_interpenetration":
        return make_bite_phantom(occlusal_gap_mm=-4.0, seed=seed)
    if scenario == "swapped_bite":
        return make_bite_phantom(swapped_bite=True, seed=seed)
    if scenario.startswith("corrupt_"):
        mode = scenario[len("corrupt_"):]
        p = make_clean_bite_phantom(seed=seed)
        bad_v, bad_f = make_corrupt_mesh_variant(p["bite_ios_vertices"], p["bite_ios_faces"], mode)
        p["bite_ios_vertices"] = bad_v
        p["bite_ios_faces"] = bad_f
        p["params"]["corrupt_mode"] = mode
        return p
    raise ValueError(f"Unsupported adversarial scenario: {scenario!r}")
