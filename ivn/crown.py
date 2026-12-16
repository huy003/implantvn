"""F08 — Virtual crown placement and static occlusal/proximal contact analysis.

Core geometric and clinical-safety invariants:
1. **Coordinate frame:** All points, axes, crown specifications, and contact
   results are strictly in ``CBCT_LPS`` (mm). Never flip coordinate signs here
   (LPS <-> RAS belongs exclusively in ``ivn.frames``).
2. **Signed distance convention:**
   - ``min_signed_distance_mm > 0``: clearance / gap between surfaces (mm).
   - ``min_signed_distance_mm == 0``: exact surface touching (mm).
   - ``min_signed_distance_mm < 0``: interpenetration / collision depth (mm),
     with ``penetrating=True`` and ``max_penetration_mm = -min_signed_distance_mm > 0``.
   - When non-penetrating (``min_signed_distance_mm >= 0``), ``penetrating=False``
     and ``max_penetration_mm = 0.0``.
3. **Rigid SE(3) invariance:** Transforming both meshes by the same rigid SE(3)
   transform verified via ``ivn.frames.assert_rigid`` leaves
   ``min_signed_distance_mm``, ``max_penetration_mm``, and ``penetrating``
   invariant, and transforms closest points equivariantly.
4. **No default clinical thresholds (``THAM_SO_MO``):** ``contact_tolerance_mm``,
   ``min_size_mm``, and ``max_size_mm`` are mandatory caller-supplied parameters
   with no hardcoded clinical defaults in code.
5. **Mesh I/O, QC, and Fail-Closed Policy:**
   - Mesh files are loaded strictly via ``ivn.mesh_io.load_mesh`` and validated
     via ``ivn.mesh_qc.check_mesh`` and ``ivn.mesh_qc.check_units`` (with
     caller-supplied ``min_size_mm``, ``max_size_mm``) for ALL provided meshes
     (``crown``, ``opposing``, and optional ``mesial``/``distal``).
   - Corrupt, empty, missing, non-finite (NaN/Inf), degenerate, non-manifold,
     non-watertight (boundary edges / open holes), inconsistently oriented,
     inward-normal (non-positive enclosed signed volume), or wrong-unit meshes
     raise ``CrownError``.
   - Both ``signed_distance_mesh_to_mesh`` and ``analyze_crown_contacts``
     compute true **two-sided** triangle-surface signed distance (vertex-face,
     face-vertex, edge-edge, and SE(3)-invariant 1-Lipschitz branch-and-bound
     interior penetration via exact generalized winding numbers).
   - Optional contacts not provided (e.g. ``mesial_mesh_path=None`` or
     ``distal_mesh_path=None``) remain ``None``, never ``0.0``.
"""
from __future__ import annotations

import os
import typing
from dataclasses import dataclass, field
from functools import cached_property
from itertools import chain
from pathlib import PurePath
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ivn.frames import FrameError, assert_rigid
from ivn.mesh_io import MeshIOError, load_mesh
from ivn.mesh_qc import MeshError, check_mesh, check_units

if typing.TYPE_CHECKING:
    from .crown_eval import CrownEvalConfig, ThicknessProfile, JoinAudit
    from .crown_bottom import CervicalJoin

# Internal numerical/structural constants (NOT clinical thresholds; underscore-prefixed).
_VALID_PERMANENT_FDI = frozenset(
    list(range(11, 19))
    + list(range(21, 29))
    + list(range(31, 39))
    + list(range(41, 49))
)
_UNIT_AXIS_TOL = 1e-5
_COLLINEAR_SIN_TOL = 1e-6
_MIN_VECTOR_NORM = 1e-9
_MIN_COMPONENT_VOLUME = 1e-15
_SURFACE_EPS = 1e-8
_ZERO_DIST_EPS = 1e-12
_CONTACT_AREA_EPS = 1e-12
_PARALLEL_EDGE_EPS = 1e-12
_BNB_TOL_MM = 5e-5
_BNB_MAX_DEPTH = 22
_BNB_BATCH_TRIS = 512
_BNB_MAX_ITERS = 64
_CONTACT_SUBDIV_MAX_DEPTH = 12
_CONTACT_MAX_ACTIVE_TRIS = 32768
_CONTACT_MIN_LEAF_AREA_MM2 = 1e-6
_PAIR_BATCH_TARGET = 200000
_BOUNDARY_PAIR_LIMIT = 32  # At most nine edge axes per candidate triangle pair.


class CrownError(Exception):
    """Raised fail-closed when crown specification, mesh loading/QC, or contact analysis fails."""


@dataclass(frozen=True)
class VirtualCrownSpec:
    """Parametric specification for a virtual prosthetic crown in ``CBCT_LPS`` (mm).

    Local right-handed orthonormal crown basis ``(b_hat, m_hat, a_hat)``:
    - ``a_hat = axis_lps / ||axis_lps||`` (unit prosthetic axis, platform -> apex).
    - Reference buccolingual direction ``b_ref`` is ``buccolingual_dir_lps`` when
      supplied, otherwise ``(1, 0, 0)`` if ``|a_hat[0]| < 0.9`` else ``(0, 1, 0)``.
      ``b_hat`` is the unit orthogonal projection of ``b_ref`` onto the plane
      perpendicular to ``a_hat`` (raise ``CrownError`` if parallel/degenerate).
    - ``m_hat = a_hat x b_hat`` (unit mesiodistal direction, ``det([b_hat, m_hat, a_hat]) = +1``).

    Attributes:
        site_fdi: Permanent FDI tooth number (``11..18, 21..28, 31..38, 41..48``;
            must be ``int``, never ``bool``).
        center_lps: Geometric crown center ``(x, y, z)`` in ``CBCT_LPS`` (mm).
        axis_lps: Unit prosthetic axis ``(dx, dy, dz)`` in ``CBCT_LPS`` pointing
            from platform toward apex (per ImplantVN planner convention, e.g.
            ``(0, 0, -1)`` for mandibular site R46; occlusal direction is ``-axis_lps``).
        buccolingual_mm: Crown extent along ``b_hat`` (mm, strictly ``> 0``).
        mesiodistal_mm: Crown extent along ``m_hat`` (mm, strictly ``> 0``).
        height_mm: Crown occlusocervical height along ``a_hat`` (mm, strictly ``> 0``).
        buccolingual_dir_lps: Optional explicit buccolingual reference vector in
            ``CBCT_LPS`` (mirrors ``ProstheticTarget.buccolingual_dir_lps`` in
            ``WP09_planner_SPEC.md``); ``None`` uses canonical LPS orthogonal basis.
        frame: Coordinate frame identifier — must be ``"CBCT_LPS"``.
    """

    site_fdi: int
    center_lps: tuple[float, float, float]
    axis_lps: tuple[float, float, float]
    buccolingual_mm: float
    mesiodistal_mm: float
    height_mm: float
    buccolingual_dir_lps: tuple[float, float, float] | None = None
    frame: str = "CBCT_LPS"


@dataclass(frozen=True)
class ContactResult:
    """Static mesh-to-mesh signed distance and penetration summary in ``CBCT_LPS`` (mm).

    Attributes:
        min_signed_distance_mm: Minimum signed distance (mm) from crown to target
            mesh (positive = gap/clearance, 0 = touching, negative = penetration depth).
        max_penetration_mm: Non-negative maximum interpenetration depth (mm):
            ``0.0`` if non-penetrating, ``-min_signed_distance_mm`` if penetrating.
        penetrating: ``True`` iff the two closed meshes interpenetrate.
        closest_crown_point_lps: Witness point on the crown surface in ``CBCT_LPS`` (mm).
        closest_other_point_lps: Witness point on the opposing/adjacent surface in ``CBCT_LPS`` (mm).
        contact_area_mm2: Estimated contact patch area (mm^2) within ``contact_tolerance_mm``,
            or ``None`` if not computed/applicable.
        frame: Coordinate frame identifier — must be ``"CBCT_LPS"``.
    """

    min_signed_distance_mm: float
    max_penetration_mm: float
    penetrating: bool
    closest_crown_point_lps: tuple[float, float, float]
    closest_other_point_lps: tuple[float, float, float]
    contact_area_mm2: float | None
    frame: str = "CBCT_LPS"


@dataclass(frozen=True)
class CrownAnalysisResult:
    """Combined crown mesh, QC reports, and static occlusal/proximal contact results.

    Attributes:
        crown_vertices: Validated crown vertices ``(N, 3)`` float64 in ``CBCT_LPS`` (mm).
        crown_faces: Validated crown triangle indices ``(M, 3)`` int64.
        spec: Optional ``VirtualCrownSpec`` if supplied by caller; ``None`` when unknown.
        occlusal_contact: Occlusal contact analysis against the opposing mesh, or ``None``.
        mesial_contact: Proximal contact analysis against the mesial mesh, or ``None`` if omitted.
        distal_contact: Proximal contact analysis against the distal mesh, or ``None`` if omitted.
        qc_reports: Mapping of mesh role (e.g. ``"crown"``, ``"opposing"``, ``"mesial"``,
            ``"distal"``) to ``ivn.mesh_qc.check_mesh`` report dictionaries.
        frame: Coordinate frame identifier — must be ``"CBCT_LPS"``.
    """

    crown_vertices: np.ndarray
    crown_faces: np.ndarray
    spec: VirtualCrownSpec | None
    occlusal_contact: ContactResult | None
    mesial_contact: ContactResult | None
    distal_contact: ContactResult | None
    qc_reports: dict[str, Any]
    frame: str = "CBCT_LPS"


# ===========================================================================
# Validation helpers (fail closed -> CrownError)
# ===========================================================================


def _is_bool_like(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == bool:
            return True
        if value.ndim == 0 and isinstance(value.item(), (bool, np.bool_)):
            return True
    return False


def _validate_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if _is_bool_like(value):
        raise CrownError(f"{name} must be a real float, not bool ({value!r})")
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise CrownError(f"{name} must be a scalar float, got ndarray of shape {value.shape}")
        value = value.item()
        if _is_bool_like(value):
            raise CrownError(f"{name} must be a real float, not bool ({value!r})")
    if isinstance(value, (str, bytes, dict, list, tuple, complex, np.complexfloating)):
        raise CrownError(f"{name} must be a scalar float, got {type(value).__name__}")
    try:
        fval = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrownError(f"{name} must be a finite float, got {value!r}") from exc
    if not np.isfinite(fval):
        raise CrownError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if strict_min:
            if not (fval > min_value):
                raise CrownError(f"{name} must be > {min_value}, got {fval}")
        else:
            if not (fval >= min_value):
                raise CrownError(f"{name} must be >= {min_value}, got {fval}")
    return fval


def _validate_vec3(name: str, value: Any) -> np.ndarray:
    if value is None or isinstance(value, (str, bytes, dict)) or _is_bool_like(value):
        raise CrownError(f"{name} must be a 3-element finite numeric vector, got {value!r}")
    if isinstance(value, (list, tuple)):
        if len(value) != 3:
            raise CrownError(f"{name} must have length 3, got {len(value)}")
        for item in value:
            if _is_bool_like(item):
                raise CrownError(f"{name} must not contain bool elements: {value!r}")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrownError(f"{name} must be a finite numeric vector") from exc
    if raw.dtype.kind not in "iuf" or raw.ndim != 1 or raw.shape[0] != 3:
        raise CrownError(
            f"{name} must have shape (3,) and numeric dtype, got shape={raw.shape}, dtype={raw.dtype}"
        )
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CrownError(f"{name} could not be converted to float64 vector: {exc}") from exc
    if not np.all(np.isfinite(arr)):
        raise CrownError(f"{name} must contain only finite numbers, got {value!r}")
    return arr


def _validate_spec(
    spec: VirtualCrownSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Validate ``VirtualCrownSpec`` and return ``(center, b_hat, m_hat, a_hat, bl, md, h)``."""
    if not isinstance(spec, VirtualCrownSpec):
        raise CrownError(f"spec must be a VirtualCrownSpec instance, got {type(spec).__name__}")
    if spec.frame != "CBCT_LPS":
        raise CrownError(f"VirtualCrownSpec.frame must be 'CBCT_LPS', got {spec.frame!r}")

    if _is_bool_like(spec.site_fdi) or not isinstance(spec.site_fdi, (int, np.integer)):
        raise CrownError(f"site_fdi must be a permanent FDI int (not bool), got {spec.site_fdi!r}")
    if int(spec.site_fdi) not in _VALID_PERMANENT_FDI:
        raise CrownError(f"site_fdi={spec.site_fdi} is not a valid permanent FDI tooth number")

    center = _validate_vec3("center_lps", spec.center_lps)
    axis_raw = _validate_vec3("axis_lps", spec.axis_lps)
    axis_norm = float(np.linalg.norm(axis_raw))
    if abs(axis_norm - 1.0) > _UNIT_AXIS_TOL:
        raise CrownError(f"axis_lps must be a unit vector (||axis||={axis_norm:.6g} != 1)")
    a_hat = axis_raw / axis_norm

    bl_mm = _validate_finite_float("buccolingual_mm", spec.buccolingual_mm, min_value=0.0, strict_min=True)
    md_mm = _validate_finite_float("mesiodistal_mm", spec.mesiodistal_mm, min_value=0.0, strict_min=True)
    h_mm = _validate_finite_float("height_mm", spec.height_mm, min_value=0.0, strict_min=True)

    if spec.buccolingual_dir_lps is None:
        b_ref = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(a_hat[0]) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
    else:
        b_ref = _validate_vec3("buccolingual_dir_lps", spec.buccolingual_dir_lps)
        b_ref_norm = float(np.linalg.norm(b_ref))
        if b_ref_norm <= _MIN_VECTOR_NORM:
            raise CrownError("buccolingual_dir_lps must be a non-zero vector")
        b_ref = b_ref / b_ref_norm

    b_perp = b_ref - float(np.dot(b_ref, a_hat)) * a_hat
    b_perp_norm = float(np.linalg.norm(b_perp))
    if b_perp_norm <= _COLLINEAR_SIN_TOL:
        raise CrownError("buccolingual_dir_lps is parallel/collinear with axis_lps")
    b_hat = b_perp / b_perp_norm

    m_hat = np.cross(a_hat, b_hat)
    m_norm = float(np.linalg.norm(m_hat))
    if m_norm <= _MIN_VECTOR_NORM:
        raise CrownError("Failed to construct orthonormal crown basis")
    m_hat = m_hat / m_norm

    return center, b_hat, m_hat, a_hat, bl_mm, md_mm, h_mm


def _extract_edge_keys(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return directed half-edges ``(3M, 2)`` and sorted undirected edges ``(3M, 2)``."""
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e20 = faces[:, [2, 0]]
    directed = np.concatenate((e01, e12, e20), axis=0)
    undirected = np.sort(directed, axis=1)
    return directed, undirected


def _signed_volume_faces(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute translation-stabilized enclosed signed volume for a closed shell."""
    origin = vertices[int(faces[0, 0])]
    v0 = vertices[faces[:, 0]] - origin
    v1 = vertices[faces[:, 1]] - origin
    v2 = vertices[faces[:, 2]] - origin
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _validate_closed_outward_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    role: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Validate mesh via ``ivn.mesh_qc.check_mesh`` + closed 2-manifold + outward normals."""
    try:
        qc = check_mesh(vertices, faces)
    except (MeshError, TypeError, ValueError) as exc:
        raise CrownError(f"{role} mesh failed QC validation: {exc}") from exc

    if not qc["ok"]:
        raise CrownError(
            f"{role} mesh failed QC: degenerate_faces={qc['degenerate_faces']}, "
            f"non_manifold_edges={qc['non_manifold_edges']}"
        )

    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int64)
    n_verts = len(v)
    n_faces = len(f)

    if n_faces < 4:
        raise CrownError(f"{role} mesh has only {n_faces} faces; cannot form a closed 3D solid")

    directed, undirected = _extract_edge_keys(f)

    if n_verts < (1 << 32):
        u_keys = (undirected[:, 0].astype(np.uint64) << np.uint64(32)) | undirected[:, 1].astype(np.uint64)
        _, u_counts = np.unique(u_keys, return_counts=True)
        d_keys = (directed[:, 0].astype(np.uint64) << np.uint64(32)) | directed[:, 1].astype(np.uint64)
        d_uniq = np.unique(d_keys)
    else:
        _, u_counts = np.unique(undirected, axis=0, return_counts=True)
        d_uniq = np.unique(directed, axis=0)

    n_bnd = int(np.sum(u_counts == 1))
    n_nm = int(np.sum(u_counts > 2))
    if n_bnd > 0:
        raise CrownError(f"{role} mesh is open / non-watertight ({n_bnd} boundary edges)")
    if n_nm > 0:
        raise CrownError(f"{role} mesh has {n_nm} non-manifold edges")
    if len(d_uniq) != 3 * n_faces:
        raise CrownError(f"{role} mesh has inconsistent face winding (duplicate directed half-edges)")

    from .mesh_ops import MeshOpsError, mesh_topology_report
    try:
        topo = mesh_topology_report(v, f)
    except (MeshOpsError, TypeError, ValueError) as exc:
        raise CrownError(f"{role} mesh failed topology validation: {exc}") from exc
    if topo.n_nonmanifold_vertices > 0:
        raise CrownError(
            f"{role} mesh has {topo.n_nonmanifold_vertices} non-manifold/pinched vertex(es); "
            "surface must be a closed 2-manifold"
        )

    # Verify every face-connected shell has strictly positive enclosed volume (outward normals)
    # and genus-0 sphere topology (Euler characteristic == 2).
    face_ids = np.tile(np.arange(n_faces, dtype=np.int64), 3)
    if n_verts < (1 << 32):
        order = np.argsort(u_keys, kind="mergesort")
    else:
        order = np.lexsort((undirected[:, 1], undirected[:, 0]))
    paired_faces = face_ids[order].reshape(-1, 2)
    rows = np.concatenate((paired_faces[:, 0], paired_faces[:, 1]))
    cols = np.concatenate((paired_faces[:, 1], paired_faces[:, 0]))
    adj = csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(n_faces, n_faces),
    )
    n_comp, comp_labels = connected_components(adj, directed=False)
    for comp_idx in range(n_comp):
        comp_faces = f[comp_labels == comp_idx]
        n_v_comp = int(len(np.unique(comp_faces)))
        n_f_comp = int(len(comp_faces))
        n_e_comp = (3 * n_f_comp) // 2
        chi_comp = n_v_comp - n_e_comp + n_f_comp
        if chi_comp != 2:
            raise CrownError(
                f"{role} mesh component {comp_idx} has Euler characteristic {chi_comp} != 2 "
                "(non-zero genus is not supported as a closed solid crown shell)"
            )
        vol = _signed_volume_faces(v, comp_faces)
        if not np.isfinite(vol) or vol <= _MIN_COMPONENT_VOLUME:
            raise CrownError(
                f"{role} mesh component {comp_idx} has non-positive signed volume ({vol:.6g}); "
                "normals must point strictly outward"
            )

    return v, f, qc


def _extract_unique_edges(faces: np.ndarray, n_vertices: int) -> np.ndarray:
    """Return unique undirected vertex index pairs ``(E, 2)`` int64."""
    _, undirected = _extract_edge_keys(faces)
    if n_vertices < (1 << 32):
        u_keys = (undirected[:, 0].astype(np.uint64) << np.uint64(32)) | undirected[:, 1].astype(np.uint64)
        _, first_idx = np.unique(u_keys, return_index=True)
        return np.ascontiguousarray(undirected[first_idx], dtype=np.int64)
    return np.ascontiguousarray(np.unique(undirected, axis=0), dtype=np.int64)


# ===========================================================================
# Exact vectorized geometric primitives (NumPy 1.26+ / Python 3.9+)
# ===========================================================================


def _closest_points_on_triangles_pairs(
    points: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Exact Voronoi-region projection of ``points[k]`` onto triangle ``(a[k], b[k], c[k])``.

    Implements Ericson (*Real-Time Collision Detection*, §5.1.5) vectorized over ``(K, 3)``.
    """
    ab = b - a
    ac = c - a
    ap = points - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = points - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = points - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default: face interior (Region ABC)
    denom_abc = va + vb + vc
    safe_abc = np.where(denom_abc > 0.0, denom_abc, 1.0)
    v_abc = vb / safe_abc
    w_abc = vc / safe_abc
    out = a + v_abc[:, None] * ab + w_abc[:, None] * ac

    # Region BC (edge BC)
    d4_m_d3 = d4 - d3
    d5_m_d6 = d5 - d6
    denom_bc = d4_m_d3 + d5_m_d6
    mask_bc = (va <= 0.0) & (d4_m_d3 >= 0.0) & (d5_m_d6 >= 0.0)
    if np.any(mask_bc):
        dbc = denom_bc[mask_bc]
        w_bc = np.where(dbc > 0.0, d4_m_d3[mask_bc] / np.where(dbc > 0.0, dbc, 1.0), 0.0)
        out[mask_bc] = b[mask_bc] + w_bc[:, None] * (c[mask_bc] - b[mask_bc])

    # Region AC (edge AC)
    denom_ac = d2 - d6
    mask_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(mask_ac):
        dac = denom_ac[mask_ac]
        w_ac = np.where(dac > 0.0, d2[mask_ac] / np.where(dac > 0.0, dac, 1.0), 0.0)
        out[mask_ac] = a[mask_ac] + w_ac[:, None] * ac[mask_ac]

    # Region C (vertex C)
    mask_c = (d6 >= 0.0) & (d5 <= d6)
    if np.any(mask_c):
        out[mask_c] = c[mask_c]

    # Region AB (edge AB)
    denom_ab = d1 - d3
    mask_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(mask_ab):
        dab = denom_ab[mask_ab]
        v_ab = np.where(dab > 0.0, d1[mask_ab] / np.where(dab > 0.0, dab, 1.0), 0.0)
        out[mask_ab] = a[mask_ab] + v_ab[:, None] * ab[mask_ab]

    # Region B (vertex B)
    mask_b = (d3 >= 0.0) & (d4 <= d3)
    if np.any(mask_b):
        out[mask_b] = b[mask_b]

    # Region A (vertex A)
    mask_a = (d1 <= 0.0) & (d2 <= 0.0)
    if np.any(mask_a):
        out[mask_a] = a[mask_a]

    return out


def _closest_points_segments_pairs(
    p1: np.ndarray,
    q1: np.ndarray,
    p2: np.ndarray,
    q2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closest points between segment pairs ``[p1[k], q1[k]]`` and ``[p2[k], q2[k]]``.

    Implements Ericson (*Real-Time Collision Detection*, §5.1.9) vectorized over ``(K, 3)``.
    Returns ``(c1, c2, dist2)``.
    """
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2

    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)

    safe_a = np.where(a > 0.0, a, 1.0)
    safe_e = np.where(e > 0.0, e, 1.0)
    denom = a * e - b * b
    non_parallel = denom > (_PARALLEL_EDGE_EPS * a * e)
    safe_denom = np.where(non_parallel, denom, 1.0)

    s = np.where(non_parallel, np.clip((b * f - c * e) / safe_denom, 0.0, 1.0), 0.0)
    t_num = b * s + f

    t = np.empty_like(s)
    below = t_num < 0.0
    above = t_num > e
    mid = ~(below | above)

    if np.any(below):
        t[below] = 0.0
        s[below] = np.clip(-c[below] / safe_a[below], 0.0, 1.0)
    if np.any(above):
        t[above] = 1.0
        s[above] = np.clip((b[above] - c[above]) / safe_a[above], 0.0, 1.0)
    if np.any(mid):
        t[mid] = t_num[mid] / safe_e[mid]

    c1 = p1 + s[:, None] * d1
    c2 = p2 + t[:, None] * d2
    diff = c1 - c2
    dist2 = np.einsum("ij,ij->i", diff, diff)
    return c1, c2, dist2


class _MeshQueryAccel:
    """Precomputed triangle geometry, AABBs, and KD-tree upper bound accelerator."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        self.vertices = vertices
        self.faces = faces
        self.v0 = vertices[faces[:, 0]]
        self.v1 = vertices[faces[:, 1]]
        self.v2 = vertices[faces[:, 2]]
        self.tri_min = np.minimum(np.minimum(self.v0, self.v1), self.v2)
        self.tri_max = np.maximum(np.maximum(self.v0, self.v1), self.v2)
        self.bbox_min = self.tri_min.min(axis=0)
        self.bbox_max = self.tri_max.max(axis=0)
        self.centroids = (self.v0 + self.v1 + self.v2) / 3.0
        self.n2 = np.cross(self.v1 - self.v0, self.v2 - self.v0)
        n2_norm = np.linalg.norm(self.n2, axis=1)
        self.areas = 0.5 * n2_norm
        self.unit_normals = self.n2 / np.where(n2_norm > 0.0, n2_norm, 1.0)[:, None]
        self.used_vertex_indices = np.unique(faces)
        self.used_vertices = vertices[self.used_vertex_indices]

    def _prepare_edges(self):
        # Collision-only iterations do not need the edge-distance index.
        if hasattr(self, "edges"):
            return
        vertices = self.vertices
        self.edges = _extract_unique_edges(self.faces, len(vertices))
        self.edge_p = vertices[self.edges[:, 0]]
        self.edge_q = vertices[self.edges[:, 1]]
        self.edge_min = np.minimum(self.edge_p, self.edge_q)
        self.edge_max = np.maximum(self.edge_p, self.edge_q)

    @cached_property
    def _ub_tree(self):
        # Build the nearest-surface index only for actual distance queries.
        vertices, faces = self.vertices, self.faces
        vert_to_tri = np.empty(len(vertices), dtype=np.int64)
        face_arange = np.arange(len(faces), dtype=np.int64)
        vert_to_tri[faces[:, 0]] = face_arange
        vert_to_tri[faces[:, 1]] = face_arange
        vert_to_tri[faces[:, 2]] = face_arange
        self._ub_points = np.vstack((self.used_vertices, self.centroids))
        self._ub_tri_ids = np.concatenate((vert_to_tri[self.used_vertex_indices], face_arange))
        return cKDTree(self._ub_points)

    def closest_points_with_tri(
        self,
        points: np.ndarray,
        *,
        tie_priority: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return distance, projection and face ID. Optional priority breaks numerical ties."""
        pts = np.asarray(points, dtype=np.float64)
        n_pts = len(pts)
        if n_pts == 0:
            return (
                np.empty((0,), dtype=np.float64),
                np.empty((0, 3), dtype=np.float64),
                np.empty((0,), dtype=np.int64),
            )

        n_tris = len(self.faces)
        ub_dist, ub_idx = self._ub_tree.query(pts, k=1)
        ub_dist = np.asarray(ub_dist, dtype=np.float64)
        ub_idx_arr = np.asarray(ub_idx, dtype=np.int64)
        best_d2 = ub_dist * ub_dist
        best_pts = self._ub_points[ub_idx_arr].copy()
        best_tri = self._ub_tri_ids[ub_idx_arr].copy()

        chunk_size = max(1, _PAIR_BATCH_TARGET // max(n_tris, 1))
        for start in range(0, n_pts, chunk_size):
            end = min(n_pts, start + chunk_size)
            p_chunk = pts[start:end]
            ub2_chunk = best_d2[start:end]

            # Exact AABB lower bound: dist(p, AABB(tri))^2 <= dist(p, tri)^2.
            dx = np.maximum(
                0.0,
                np.maximum(self.tri_min[None, :, 0] - p_chunk[:, None, 0], p_chunk[:, None, 0] - self.tri_max[None, :, 0]),
            )
            dy = np.maximum(
                0.0,
                np.maximum(self.tri_min[None, :, 1] - p_chunk[:, None, 1], p_chunk[:, None, 1] - self.tri_max[None, :, 1]),
            )
            dz = np.maximum(
                0.0,
                np.maximum(self.tri_min[None, :, 2] - p_chunk[:, None, 2], p_chunk[:, None, 2] - self.tri_max[None, :, 2]),
            )
            aabb_d2 = dx * dx + dy * dy + dz * dz

            # Conservative slack prevents floating-point false pruning.
            slack = 1e-12 + 1e-12 * ub2_chunk[:, None]
            cand_q, cand_t = np.nonzero(aabb_d2 <= ub2_chunk[:, None] + slack)
            if len(cand_q) == 0:
                continue

            proj = _closest_points_on_triangles_pairs(
                p_chunk[cand_q],
                self.v0[cand_t],
                self.v1[cand_t],
                self.v2[cand_t],
            )
            diff = p_chunk[cand_q] - proj
            pair_d2 = np.einsum("ij,ij->i", diff, diff)

            # Reduce minimum per local query point.
            order = np.lexsort((pair_d2, cand_q))
            q_sorted = cand_q[order]
            first_mask = np.empty(len(q_sorted), dtype=bool)
            first_mask[0] = True
            first_mask[1:] = q_sorted[1:] != q_sorted[:-1]
            best_order = order[first_mask]

            q_best = cand_q[best_order]
            t_best = cand_t[best_order]
            d2_best = pair_d2[best_order]
            p_best = proj[best_order]

            global_q = start + q_best
            improved = d2_best < best_d2[global_q]
            if np.any(improved):
                best_d2[global_q[improved]] = d2_best[improved]
                best_pts[global_q[improved]] = p_best[improved]
                best_tri[global_q[improved]] = t_best[improved]

            if tie_priority is not None:
                # Include ties with the initial KD seed (including shared vertices).
                # Keep the true minimum distance even when the more conservative
                # normal belongs to a face a numerical zero farther away.
                tied = np.sqrt(pair_d2) <= np.sqrt(ub2_chunk[cand_q]) + _ZERO_DIST_EPS
                q, t = cand_q[tied], cand_t[tied]
                priority = np.full(len(p_chunk), -np.inf)
                np.maximum.at(priority, q, tie_priority[t])
                take = tie_priority[t] == priority[q]
                best_tri[start + q[take]] = t[take]

        return np.sqrt(np.maximum(best_d2, 0.0)), best_pts, best_tri

    def closest_points(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return exact ``(distances, closest_points)`` from ``points (K, 3)`` to mesh surface."""
        dist, pts, _ = self.closest_points_with_tri(points)
        return dist, pts

    def winding_numbers(self, points: np.ndarray) -> np.ndarray:
        """Exact Generalized Winding Number via Van Oosterom & Strackee (1983) solid angle."""
        pts = np.asarray(points, dtype=np.float64)
        n_pts = len(pts)
        wn = np.zeros(n_pts, dtype=np.float64)
        if n_pts == 0:
            return wn

        # Strictly outside mesh AABB -> mathematically guaranteed wn == 0.0.
        in_box = np.all((pts > self.bbox_min) & (pts < self.bbox_max), axis=1)
        active_idx = np.nonzero(in_box)[0]
        if len(active_idx) == 0:
            return wn

        active_pts = pts[active_idx]
        n_tris = len(self.faces)
        chunk_size = max(1, _PAIR_BATCH_TARGET // max(n_tris, 1))
        total_omega = np.zeros(len(active_idx), dtype=np.float64)

        for start in range(0, len(active_idx), chunk_size):
            end = min(len(active_idx), start + chunk_size)
            p_chunk = active_pts[start:end]  # (C, 3)

            a = self.v0[None, :, :] - p_chunk[:, None, :]
            b = self.v1[None, :, :] - p_chunk[:, None, :]
            c = self.v2[None, :, :] - p_chunk[:, None, :]

            la = np.linalg.norm(a, axis=2)
            lb = np.linalg.norm(b, axis=2)
            lc = np.linalg.norm(c, axis=2)

            # Algebraically a . (b x c) == a . ((v1 - v0) x (v2 - v0)) == a . n2, avoiding cross cancellation.
            num = np.einsum("ijk,jk->ij", a, self.n2)
            ab = np.einsum("ijk,ijk->ij", a, b)
            bc = np.einsum("ijk,ijk->ij", b, c)
            ca = np.einsum("ijk,ijk->ij", c, a)
            denom = la * lb * lc + ab * lc + bc * la + ca * lb

            omega = 2.0 * np.arctan2(num, denom)
            total_omega[start:end] = np.sum(omega, axis=1)

        wn[active_idx] = total_omega / (4.0 * np.pi)
        return wn

    def signed_distances_with_tri(
        self,
        points: np.ndarray,
        *,
        tie_priority: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(signed_dist, closest_pts, strictly_inside, closest_tri_ids)``."""
        dist, closest, tri_ids = self.closest_points_with_tri(points, tie_priority=tie_priority)
        inside = np.zeros(len(points), dtype=bool)
        if len(points) == 0:
            return dist, closest, inside, tri_ids

        in_box = np.all((points > self.bbox_min) & (points < self.bbox_max), axis=1)
        check_mask = in_box & (dist > _ZERO_DIST_EPS)
        if np.any(check_mask):
            wn = self.winding_numbers(points[check_mask])
            inside[check_mask] = wn > 0.5

        sd = np.where(inside, -dist, np.where(dist <= _ZERO_DIST_EPS, 0.0, dist))
        return sd, closest, inside, tri_ids

    def signed_distances(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(signed_dist, closest_pts, strictly_inside)`` for ``points (K, 3)``."""
        sd, closest, inside, _ = self.signed_distances_with_tri(points)
        return sd, closest, inside


def _triangle_vertex_dists_to_dst_tri(
    src_tris: np.ndarray,
    dst: _MeshQueryAccel,
    dst_tri_ids: np.ndarray,
) -> np.ndarray:
    """Return exact vertex-to-triangle distances ``(N, 3)`` from each vertex of ``src_tris`` to ``dst_tri_ids``."""
    n = len(src_tris)
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)

    pts = src_tris.reshape(3 * n, 3)
    rep_ids = np.repeat(dst_tri_ids, 3)
    proj = _closest_points_on_triangles_pairs(
        pts,
        dst.v0[rep_ids],
        dst.v1[rep_ids],
        dst.v2[rep_ids],
    )
    diff = pts - proj
    d2 = np.einsum("ij,ij->i", diff, diff).reshape(n, 3)
    return np.sqrt(np.maximum(d2, 0.0))


def _convex_triangle_dist_upper_bound(
    src_tris: np.ndarray,
    dst: _MeshQueryAccel,
    dst_tri_ids: np.ndarray,
) -> np.ndarray:
    """Exact upper bound ``max_{x in T} d(x, S_dst) <= max_{i=0..2} d(v_i, T_dst)``.

    Because every single triangle ``T_dst`` of ``dst`` is a convex subset of ``S_dst``,
    ``x -> d(x, T_dst)`` is convex on R^3 and attains its maximum over ``T`` at a vertex
    of ``T``. Holds for arbitrary convex or non-convex meshes and is strictly SE(3)-invariant.
    """
    if len(src_tris) == 0:
        return np.empty((0,), dtype=np.float64)
    return _triangle_vertex_dists_to_dst_tri(src_tris, dst, dst_tri_ids).max(axis=1)


def _dual_convex_upper_bound(d_a: np.ndarray, d_b: np.ndarray) -> np.ndarray:
    """Exact minimax dual bound ``min_{a in [0,1]} max_{i=0..2} ((1-a) d_a[i] + a d_b[i])``.

    For any two triangles ``F_a, F_b subset S_dst``, ``(1-a) d(x, F_a) + a d(x, F_b)`` is
    convex on ``T`` and everywhere ``>= d(x, S_dst)``. Tightly collapses 1D/2D medial ridges.
    """
    best = np.minimum(d_a.max(axis=1), d_b.max(axis=1))
    diff = d_b - d_a
    alphas = [np.full(len(d_a), 0.5, dtype=np.float64)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        denom = diff[:, i] - diff[:, j]
        nz = np.abs(denom) > 1e-15
        safe_d = np.where(nz, denom, 1.0)
        raw = np.where(nz, (d_a[:, j] - d_a[:, i]) / safe_d, 0.5)
        alphas.append(np.clip(raw, 0.0, 1.0))
    for alpha in alphas:
        val = np.max((1.0 - alpha)[:, None] * d_a + alpha[:, None] * d_b, axis=1)
        best = np.minimum(best, val * (1.0 + 1e-14))
    return best


def _subdivide_triangles_1to4(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split each triangle ``(K, 3, 3)`` into 4 congruent midpoint sub-triangles ``(4K, 3, 3)``.

    Also returns the concatenated edge midpoints ``(3K, 3)`` for immediate interior sampling.
    """
    a0 = tris[:, 0, :]
    a1 = tris[:, 1, :]
    a2 = tris[:, 2, :]
    m01 = 0.5 * (a0 + a1)
    m12 = 0.5 * (a1 + a2)
    m20 = 0.5 * (a2 + a0)

    t0 = np.stack((a0, m01, m20), axis=1)
    t1 = np.stack((m01, a1, m12), axis=1)
    t2 = np.stack((m20, m12, a2), axis=1)
    t3 = np.stack((m01, m12, m20), axis=1)
    children = np.concatenate((t0, t1, t2, t3), axis=0)
    mids = np.concatenate((m01, m12, m20), axis=0)
    return children, mids


def _min_edge_to_edge(
    accel_a: _MeshQueryAccel,
    accel_b: _MeshQueryAccel,
    upper_bound_d2: float,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Exact minimum edge-to-edge squared distance using AABB pruning against ``upper_bound_d2``."""
    best_d2 = float(upper_bound_d2)
    best_pa: np.ndarray | None = None
    best_pb: np.ndarray | None = None

    accel_a._prepare_edges()
    accel_b._prepare_edges()
    n_a = len(accel_a.edges)
    n_b = len(accel_b.edges)
    if n_a == 0 or n_b == 0 or best_d2 <= 0.0:
        return best_d2, best_pa, best_pb

    chunk_size = max(1, _PAIR_BATCH_TARGET // max(n_b, 1))
    for start in range(0, n_a, chunk_size):
        end = min(n_a, start + chunk_size)
        a_min = accel_a.edge_min[start:end]
        a_max = accel_a.edge_max[start:end]

        dx = np.maximum(
            0.0,
            np.maximum(a_min[:, None, 0] - accel_b.edge_max[None, :, 0], accel_b.edge_min[None, :, 0] - a_max[:, None, 0]),
        )
        dy = np.maximum(
            0.0,
            np.maximum(a_min[:, None, 1] - accel_b.edge_max[None, :, 1], accel_b.edge_min[None, :, 1] - a_max[:, None, 1]),
        )
        dz = np.maximum(
            0.0,
            np.maximum(a_min[:, None, 2] - accel_b.edge_max[None, :, 2], accel_b.edge_min[None, :, 2] - a_max[:, None, 2]),
        )
        aabb_d2 = dx * dx + dy * dy + dz * dz

        slack = 1e-12 + 1e-12 * best_d2
        ia, ib = np.nonzero(aabb_d2 <= best_d2 + slack)
        if len(ia) == 0:
            continue

        ga = start + ia
        c1, c2, d2 = _closest_points_segments_pairs(
            accel_a.edge_p[ga],
            accel_a.edge_q[ga],
            accel_b.edge_p[ib],
            accel_b.edge_q[ib],
        )
        local_idx = int(np.argmin(d2))
        local_d2 = float(d2[local_idx])
        if local_d2 < best_d2:
            best_d2 = local_d2
            best_pa = c1[local_idx].copy()
            best_pb = c2[local_idx].copy()

    return best_d2, best_pa, best_pb


def _plane_cut_interval(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    d0: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    line_dir: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D projection interval ``[t_min, t_max]`` of ``triangle cap plane`` along ``line_dir``."""
    t0 = np.einsum("ij,ij->i", p0, line_dir)
    t1 = np.einsum("ij,ij->i", p1, line_dir)
    t2 = np.einsum("ij,ij->i", p2, line_dir)

    n = len(p0)
    vals_min = np.full((n, 6), np.inf, dtype=np.float64)
    vals_max = np.full((n, 6), -np.inf, dtype=np.float64)

    for idx, (ti, di) in enumerate(((t0, d0), (t1, d1), (t2, d2))):
        on_pl = np.abs(di) <= eps
        vals_min[on_pl, idx] = ti[on_pl]
        vals_max[on_pl, idx] = ti[on_pl]

    for idx, (ta, tb, da, db) in enumerate(
        ((t0, t1, d0, d1), (t1, t2, d1, d2), (t2, t0, d2, d0)),
        start=3,
    ):
        cross = ((da > eps) & (db < -eps)) | ((da < -eps) & (db > eps))
        if np.any(cross):
            da_c = da[cross]
            db_c = db[cross]
            t_cross = (da_c * tb[cross] - db_c * ta[cross]) / (da_c - db_c)
            vals_min[cross, idx] = t_cross
            vals_max[cross, idx] = t_cross

    return vals_min.min(axis=1), vals_max.max(axis=1)


def _triangles_may_intersect_mesh(
    tris: np.ndarray,
    dst: _MeshQueryAccel,
) -> np.ndarray:
    """Exact SE(3)-invariant zero-false-negative test for ``T cap S_dst != empty``.

    Used for exact connectedness pruning: an exterior triangle (centroid outside
    ``dst``) that does not intersect any triangle of ``S_dst`` cannot contain any
    point inside ``int(Omega_dst)``.
    """
    n_src = len(tris)
    n_dst = len(dst.faces)
    may_hit = np.zeros(n_src, dtype=bool)
    if n_src == 0 or n_dst == 0:
        return may_hit

    eps = 1e-10
    s0 = tris[:, 0, :]
    s1 = tris[:, 1, :]
    s2 = tris[:, 2, :]
    s_min = tris.min(axis=1)
    s_max = tris.max(axis=1)
    s_n2 = np.cross(s1 - s0, s2 - s0)
    s_norm = np.linalg.norm(s_n2, axis=1)
    s_unit_n = s_n2 / np.where(s_norm > 0.0, s_norm, 1.0)[:, None]

    chunk_size = max(1, _PAIR_BATCH_TARGET // max(n_dst, 1))
    for start in range(0, n_src, chunk_size):
        end = min(n_src, start + chunk_size)
        cmin = s_min[start:end]
        cmax = s_max[start:end]

        ov = (
            (cmin[:, None, 0] <= dst.tri_max[None, :, 0] + eps)
            & (cmax[:, None, 0] >= dst.tri_min[None, :, 0] - eps)
            & (cmin[:, None, 1] <= dst.tri_max[None, :, 1] + eps)
            & (cmax[:, None, 1] >= dst.tri_min[None, :, 1] - eps)
            & (cmin[:, None, 2] <= dst.tri_max[None, :, 2] + eps)
            & (cmax[:, None, 2] >= dst.tri_min[None, :, 2] - eps)
        )
        si, di = np.nonzero(ov)
        if len(si) == 0:
            continue

        gsi = start + si
        # 1) Separating plane of source triangle T_src.
        ns = s_unit_n[gsi]
        p_s0 = s0[gsi]
        du0 = np.einsum("ij,ij->i", dst.v0[di] - p_s0, ns)
        du1 = np.einsum("ij,ij->i", dst.v1[di] - p_s0, ns)
        du2 = np.einsum("ij,ij->i", dst.v2[di] - p_s0, ns)
        sep_s = (np.minimum(np.minimum(du0, du1), du2) > eps) | (np.maximum(np.maximum(du0, du1), du2) < -eps)
        keep = ~sep_s
        if not np.any(keep):
            continue

        gsi = gsi[keep]
        di = di[keep]
        ns = ns[keep]
        du0 = du0[keep]
        du1 = du1[keep]
        du2 = du2[keep]

        # 2) Separating plane of destination triangle T_dst.
        nd = dst.unit_normals[di]
        p_d0 = dst.v0[di]
        dv0 = np.einsum("ij,ij->i", s0[gsi] - p_d0, nd)
        dv1 = np.einsum("ij,ij->i", s1[gsi] - p_d0, nd)
        dv2 = np.einsum("ij,ij->i", s2[gsi] - p_d0, nd)
        sep_d = (np.minimum(np.minimum(dv0, dv1), dv2) > eps) | (np.maximum(np.maximum(dv0, dv1), dv2) < -eps)
        keep2 = ~sep_d
        if not np.any(keep2):
            continue

        gsi = gsi[keep2]
        di = di[keep2]
        ns = ns[keep2]
        nd = nd[keep2]
        du0 = du0[keep2]
        du1 = du1[keep2]
        du2 = du2[keep2]
        dv0 = dv0[keep2]
        dv1 = dv1[keep2]
        dv2 = dv2[keep2]

        # 3) Möller 1D interval overlap along intersection line D = ns x nd (coplanar kept conservatively).
        line_vec = np.cross(ns, nd)
        line_norm = np.linalg.norm(line_vec, axis=1)
        coplanar = line_norm <= 1e-8
        if np.any(coplanar):
            may_hit[gsi[coplanar]] = True

        non_cop = ~coplanar
        if np.any(non_cop):
            gsi_n = gsi[non_cop]
            di_n = di[non_cop]
            l_dir = line_vec[non_cop] / line_norm[non_cop, None]
            ta_min, ta_max = _plane_cut_interval(
                s0[gsi_n], s1[gsi_n], s2[gsi_n], dv0[non_cop], dv1[non_cop], dv2[non_cop], l_dir, eps
            )
            tb_min, tb_max = _plane_cut_interval(
                dst.v0[di_n], dst.v1[di_n], dst.v2[di_n], du0[non_cop], du1[non_cop], du2[non_cop], l_dir, eps
            )
            overlap = (ta_max >= tb_min - eps) & (tb_max >= ta_min - eps)
            if np.any(overlap):
                may_hit[gsi_n[overlap]] = True

    return may_hit


def _max_penetration_bnb(
    src: _MeshQueryAccel,
    dst: _MeshQueryAccel,
    *,
    initial_depth: float = 0.0,
    stop_on_contact: bool = False,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """SE(3)-invariant 1-Lipschitz + convex-triangle branch-and-bound for max penetration depth.

    Finds ``max_{p in S_src cap int(Omega_dst)} d(p, S_dst)`` purely in intrinsic
    barycentric triangle coordinates (zero world-axis lattice bias). For every
    sub-triangle ``T`` with centroid ``c``, bounding radius ``R_T``, and closest
    destination triangle ``T_dst(c)``:
        ``ub(T) = min(R_T - s(c, dst), max_{i=0..2} d(v_i, T_dst(c)))``
    is a mathematically exact, SE(3)-invariant upper bound on interior depth over ``T``.
    With stop_on_contact, only a positive witness is needed, not the maximum.
    """
    best_depth = float(initial_depth)
    best_src_pt: np.ndarray | None = None
    best_dst_pt: np.ndarray | None = None

    # Exact SE(3)-invariant supporting-slab bounds from dst PCA frame + world AABB:
    # every interior point p in int(Omega_dst) has d(p, S_dst) <= distance to every supporting slab.
    dst_center = dst.used_vertices.mean(axis=0)
    _, _, dst_pca = np.linalg.svd(dst.used_vertices - dst_center, full_matrices=False)
    dst_proj = dst.used_vertices @ dst_pca.T
    dst_pca_min = dst_proj.min(axis=0)
    dst_pca_max = dst_proj.max(axis=0)

    def _slab_upper_bound(tris: np.ndarray) -> np.ndarray:
        ub_aabb = np.minimum(
            tris.max(axis=1) - dst.bbox_min[None, :],
            dst.bbox_max[None, :] - tris.min(axis=1),
        ).min(axis=1)
        p_pca = tris @ dst_pca.T
        ub_obb = np.minimum(
            p_pca.max(axis=1) - dst_pca_min[None, :],
            dst_pca_max[None, :] - p_pca.min(axis=1),
        ).min(axis=1)
        return np.minimum(ub_aabb, ub_obb)

    def _update_from_points(pts: np.ndarray) -> None:
        nonlocal best_depth, best_src_pt, best_dst_pt
        if len(pts) == 0:
            return
        in_bbox = np.all((pts > dst.bbox_min) & (pts < dst.bbox_max), axis=1)
        if not np.any(in_bbox):
            return
        cand = pts[in_bbox]
        sd, cl, inside, _ = dst.signed_distances_with_tri(cand)
        if np.any(inside):
            in_idx = np.nonzero(inside)[0]
            depths = -sd[in_idx]
            k = int(np.argmax(depths))
            d_val = float(depths[k])
            if d_val > best_depth:
                best_depth = d_val
                best_src_pt = cand[in_idx[k]].copy()
                best_dst_pt = cl[in_idx[k]].copy()

    def _prune_thresh() -> float:
        return (best_depth + _BNB_TOL_MM) if best_depth > _ZERO_DIST_EPS else _ZERO_DIST_EPS

    def _eval_batch_with_depths(
        tris: np.ndarray,
        depths: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal best_depth, best_src_pt, best_dst_pt
        if len(tris) == 0:
            return (
                np.empty((0, 3, 3), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((0,), dtype=np.int32),
            )

        v0 = tris[:, 0, :]
        v1 = tris[:, 1, :]
        v2 = tris[:, 2, :]
        centroids = (v0 + v1 + v2) / 3.0
        radii = np.maximum(
            np.maximum(np.linalg.norm(v0 - centroids, axis=1), np.linalg.norm(v1 - centroids, axis=1)),
            np.linalg.norm(v2 - centroids, axis=1),
        )
        sd_c, closest_c, inside_c, tri_c = dst.signed_distances_with_tri(centroids)
        if np.any(inside_c):
            in_idx = np.nonzero(inside_c)[0]
            depths_in = -sd_c[in_idx]
            k = int(np.argmax(depths_in))
            d_val = float(depths_in[k])
            if d_val > best_depth:
                best_depth = d_val
                best_src_pt = centroids[in_idx[k]].copy()
                best_dst_pt = closest_c[in_idx[k]].copy()

        # Bound 1: global 1-Lipschitz bound R_T - s(c, dst) & exact supporting-slab bound.
        ub_lip = np.minimum(radii - sd_c, _slab_upper_bound(tris))
        thresh = _prune_thresh()
        keep1 = ub_lip > thresh
        if not np.any(keep1):
            return (
                np.empty((0, 3, 3), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((0,), dtype=np.int32),
            )

        surv_tris = tris[keep1]
        surv_lip = ub_lip[keep1]
        surv_tri_ids = tri_c[keep1]
        surv_in = inside_c[keep1]
        surv_dep = depths[keep1]

        # Bound 2: exact convex-triangle bound max_{i=0..2} d(v_i, T_dst(c)) eliminates flat plateaus.
        d1_mat = _triangle_vertex_dists_to_dst_tri(surv_tris, dst, surv_tri_ids)
        ub_conv = d1_mat.max(axis=1)
        ub = np.minimum(surv_lip, ub_conv)

        keep2 = ub > thresh
        if not np.any(keep2):
            return (
                np.empty((0, 3, 3), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((0,), dtype=np.int32),
            )

        surv_tris = surv_tris[keep2]
        ub = ub[keep2]
        surv_tri_ids = surv_tri_ids[keep2]
        d1_mat = d1_mat[keep2]
        surv_in = surv_in[keep2]
        surv_dep = surv_dep[keep2]

        # Bound 2b: exact dual two-face convex bound using closest face to the farthest vertex
        # collapses 1D/2D medial ridges (e.g. L-prism inradius plateaus) in O(1) iterations.
        far_vi = np.argmax(d1_mat, axis=1)
        far_pts = surv_tris[np.arange(len(surv_tris)), far_vi]
        sd_f, cl_f, in_f, tri_f = dst.signed_distances_with_tri(far_pts)
        if np.any(in_f):
            f_idx = np.nonzero(in_f)[0]
            depths_f = -sd_f[f_idx]
            kf = int(np.argmax(depths_f))
            d_val_f = float(depths_f[kf])
            if d_val_f > best_depth:
                best_depth = d_val_f
                best_src_pt = far_pts[f_idx[kf]].copy()
                best_dst_pt = cl_f[f_idx[kf]].copy()
                thresh = _prune_thresh()
        diff_tri = tri_f != surv_tri_ids
        if np.any(diff_tri):
            d2_mat = _triangle_vertex_dists_to_dst_tri(surv_tris[diff_tri], dst, tri_f[diff_tri])
            ub_dual = _dual_convex_upper_bound(d1_mat[diff_tri], d2_mat)
            ub[diff_tri] = np.minimum(ub[diff_tri], ub_dual)
        keep2b = ub > thresh
        if not np.any(keep2b):
            return (
                np.empty((0, 3, 3), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((0,), dtype=np.int32),
            )
        surv_tris = surv_tris[keep2b]
        ub = ub[keep2b]
        surv_in = surv_in[keep2b]
        surv_dep = surv_dep[keep2b]

        # Exact connectedness pruning: exterior triangle (centroid outside dst) that does not
        # intersect any triangle of S_dst cannot contain any point inside int(Omega_dst).
        ext_mask = ~surv_in
        if np.any(ext_mask):
            ext_idx = np.nonzero(ext_mask)[0]
            hits = _triangles_may_intersect_mesh(surv_tris[ext_idx], dst)
            keep3 = np.ones(len(surv_tris), dtype=bool)
            keep3[ext_idx[~hits]] = False
            if not np.any(keep3):
                return (
                    np.empty((0, 3, 3), dtype=np.float64),
                    np.empty((0,), dtype=np.float64),
                    np.empty((0,), dtype=np.int32),
                )
            surv_tris = surv_tris[keep3]
            ub = ub[keep3]
            surv_dep = surv_dep[keep3]

        return surv_tris, ub, surv_dep

    # The distance from an interior point to any supporting box plane of
    # dst bounds its depth from above. A measured witness can exhaust that
    # bound on shallow contacts, avoiding subdivision of an entire plateau.
    # Never use a box estimate in place of a positive distance measurement.
    box_bound = np.minimum(src.bbox_max - dst.bbox_min, dst.bbox_max - src.bbox_min).min()
    if best_depth > 0 and best_depth + _ZERO_DIST_EPS >= box_bound:
        return best_depth, best_src_pt, best_dst_pt

    # Seed from exact vertices of src inside dst AABB (immediately hits vertex peaks).
    _update_from_points(src.used_vertices)
    if best_depth > 0 and (stop_on_contact or best_depth + _ZERO_DIST_EPS >= box_bound):
        return best_depth, best_src_pt, best_dst_pt

    # Fast exact separation certificate: if both closed solids are proven non-overlapping
    # (including rotated flush-touching faces), interior depth is identically 0.0 without BnB.
    if best_depth <= _ZERO_DIST_EPS:
        try:
            if not _overlaps(src, dst, ()):
                return 0.0, None, None
        except CrownError:
            pass

    # Conservative exact filter: triangles whose AABB cannot touch dst AABB have zero interior points.
    t_ov = np.all((src.tri_min <= dst.bbox_max) & (src.tri_max >= dst.bbox_min), axis=1)
    if not np.any(t_ov):
        return best_depth, best_src_pt, best_dst_pt

    init_tris = np.stack((src.v0[t_ov], src.v1[t_ov], src.v2[t_ov]), axis=1)
    pool_tris, pool_ubs, pool_depths = _eval_batch_with_depths(
        init_tris, np.zeros(len(init_tris), dtype=np.int32)
    )

    exhausted_depth_ub = 0.0
    for _ in range(_BNB_MAX_ITERS):
        if len(pool_tris) == 0 or (stop_on_contact and best_depth > 0):
            break

        thresh = _prune_thresh()
        too_deep = (pool_ubs > thresh) & (pool_depths >= _BNB_MAX_DEPTH)
        if np.any(too_deep):
            if stop_on_contact:
                raise CrownError("Could not exclude collision at subdivision limit")
            exhausted_depth_ub = max(exhausted_depth_ub, float(pool_ubs[too_deep].max()))
        alive = (pool_ubs > thresh) & (pool_depths < _BNB_MAX_DEPTH)
        if not np.any(alive):
            break
        pool_tris = pool_tris[alive]
        pool_ubs = pool_ubs[alive]
        pool_depths = pool_depths[alive]

        # Pop highest-upper-bound batch (best-first batched BnB guarantees fast convergence).
        if len(pool_tris) <= _BNB_BATCH_TRIS:
            batch_tris = pool_tris
            batch_depths = pool_depths
            pool_tris = np.empty((0, 3, 3), dtype=np.float64)
            pool_ubs = np.empty((0,), dtype=np.float64)
            pool_depths = np.empty((0,), dtype=np.int32)
        else:
            split_idx = len(pool_tris) - _BNB_BATCH_TRIS
            part = np.argpartition(pool_ubs, split_idx)
            keep_idx = part[:split_idx]
            pop_idx = part[split_idx:]
            batch_tris = pool_tris[pop_idx]
            batch_depths = pool_depths[pop_idx]
            pool_tris = pool_tris[keep_idx]
            pool_ubs = pool_ubs[keep_idx]
            pool_depths = pool_depths[keep_idx]

        children, mids = _subdivide_triangles_1to4(batch_tris)
        # Sample deduplicated edge midpoints so edge/ridge peaks converge immediately.
        clean_mids = mids.copy()
        clean_mids[clean_mids == 0.0] = 0.0
        uniq_mids = np.unique(clean_mids, axis=0)
        _update_from_points(uniq_mids)

        child_depths = np.tile(batch_depths + 1, 4)
        new_tris, new_ubs, new_deps = _eval_batch_with_depths(children, child_depths)
        if len(new_tris) > 0:
            if len(pool_tris) == 0:
                pool_tris = new_tris
                pool_ubs = new_ubs
                pool_depths = new_deps
            else:
                pool_tris = np.concatenate((pool_tris, new_tris), axis=0)
                pool_ubs = np.concatenate((pool_ubs, new_ubs), axis=0)
                pool_depths = np.concatenate((pool_depths, new_deps), axis=0)

    rem_thresh = _prune_thresh()
    rem_ub = float(pool_ubs.max()) if len(pool_ubs) > 0 else 0.0
    worst_uncertified = max(rem_ub, exhausted_depth_ub)
    if not (stop_on_contact and best_depth > 0.0):
        if worst_uncertified > rem_thresh:
            raise CrownError(
                f"Exhausted penetration branch-and-bound budget before certifying depth "
                f"(lower_bound={best_depth:.6g} mm, upper_bound={worst_uncertified:.6g} mm)"
            )
    return best_depth, best_src_pt, best_dst_pt


def _marching_triangles_contact_fraction(
    s0: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    tol: float,
) -> np.ndarray:
    """Exact area fraction of each triangle where linear interpolation of ``(s0, s1, s2) <= tol``."""
    vals = np.sort(np.column_stack((s0, s1, s2)), axis=1)
    a = vals[:, 0]
    b = vals[:, 1]
    c = vals[:, 2]

    frac = np.zeros(len(s0), dtype=np.float64)

    all_in = c <= tol
    frac[all_in] = 1.0

    # Exactly 1 vertex inside: a <= tol < b <= c
    one_in = (a <= tol) & (b > tol)
    if np.any(one_in):
        tb = (tol - a[one_in]) / (b[one_in] - a[one_in])
        tc = (tol - a[one_in]) / (c[one_in] - a[one_in])
        frac[one_in] = np.clip(tb * tc, 0.0, 1.0)

    # Exactly 2 vertices inside: a <= b <= tol < c
    two_in = (b <= tol) & (c > tol)
    if np.any(two_in):
        ta = (c[two_in] - tol) / (c[two_in] - a[two_in])
        tb = (c[two_in] - tol) / (c[two_in] - b[two_in])
        frac[two_in] = np.clip(1.0 - ta * tb, 0.0, 1.0)

    return frac


def _compute_contact_area_mm2(
    crown: _MeshQueryAccel,
    other: _MeshQueryAccel,
    tol: float,
) -> float:
    """Compute crown surface area (mm^2) where ``signed_distance(p, other) <= tol``.

    Uses exact 1-Lipschitz centroid-radius bounds AND exact convex-triangle
    upper bounds for definite accept/reject, conservative AABB pruning,
    adaptive 1-to-4 subdivision up to depth 12 for coarse boundary-straddling
    triangles, and exact linear level-set clipping on leaf triangles.
    """
    tol_eff = tol + _CONTACT_AREA_EPS
    total_crown_area = float(np.sum(crown.areas))

    # Start with crown triangles whose AABB is within tol_eff of other's AABB.
    dx = np.maximum(0.0, np.maximum(crown.tri_min[:, 0] - other.bbox_max[0], other.bbox_min[0] - crown.tri_max[:, 0]))
    dy = np.maximum(0.0, np.maximum(crown.tri_min[:, 1] - other.bbox_max[1], other.bbox_min[1] - crown.tri_max[:, 1]))
    dz = np.maximum(0.0, np.maximum(crown.tri_min[:, 2] - other.bbox_max[2], other.bbox_min[2] - crown.tri_max[:, 2]))
    init_mask = (dx * dx + dy * dy + dz * dz) <= (tol_eff * tol_eff)
    if not np.any(init_mask):
        return 0.0

    # Target leaf radius scales with tol while remaining fine enough to capture sub-mm patches on coarse faces.
    r_target = min(0.025, max(tol * 0.25, 0.005))

    active = np.stack((crown.v0[init_mask], crown.v1[init_mask], crown.v2[init_mask]), axis=1)
    leaf_chunks: list[np.ndarray] = []
    area_acc = 0.0

    for depth in range(_CONTACT_SUBDIV_MAX_DEPTH + 1):
        if len(active) == 0:
            break

        # Prune sub-triangles whose AABB is strictly farther than tol_eff from other's AABB.
        sub_min = active.min(axis=1)
        sub_max = active.max(axis=1)
        sx = np.maximum(0.0, np.maximum(sub_min[:, 0] - other.bbox_max[0], other.bbox_min[0] - sub_max[:, 0]))
        sy = np.maximum(0.0, np.maximum(sub_min[:, 1] - other.bbox_max[1], other.bbox_min[1] - sub_max[:, 1]))
        sz = np.maximum(0.0, np.maximum(sub_min[:, 2] - other.bbox_max[2], other.bbox_min[2] - sub_max[:, 2]))
        keep = (sx * sx + sy * sy + sz * sz) <= (tol_eff * tol_eff)
        if not np.any(keep):
            active = np.empty((0, 3, 3), dtype=np.float64)
            break
        active = active[keep]

        v0 = active[:, 0, :]
        v1 = active[:, 1, :]
        v2 = active[:, 2, :]
        centroids = (v0 + v1 + v2) / 3.0
        radii = np.maximum(
            np.maximum(np.linalg.norm(v0 - centroids, axis=1), np.linalg.norm(v1 - centroids, axis=1)),
            np.linalg.norm(v2 - centroids, axis=1),
        )
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

        sd_c, _, _, tri_c = other.signed_distances_with_tri(centroids)

        # Exact 1-Lipschitz bounds: |s(x) - s(c)| <= ||x - c|| <= radius.
        def_accept = (sd_c + radii) <= tol_eff
        def_reject = (sd_c - radii) > tol_eff

        # Exact convex-triangle upper bound: s(x) <= d(x, S_other) <= max_i d(v_i, T_other(c)).
        # Instantly accepts flush/parallel interior sub-triangles without over-subdivision.
        rem_mask = ~(def_accept | def_reject)
        if np.any(rem_mask):
            ub_conv = _convex_triangle_dist_upper_bound(active[rem_mask], other, tri_c[rem_mask])
            conv_accept = ub_conv <= tol_eff
            if np.any(conv_accept):
                rem_idx = np.nonzero(rem_mask)[0]
                def_accept[rem_idx[conv_accept]] = True

        if np.any(def_accept):
            area_acc += float(np.sum(areas[def_accept]))

        uncertain = ~(def_accept | def_reject)
        if not np.any(uncertain):
            active = np.empty((0, 3, 3), dtype=np.float64)
            break

        u_tris = active[uncertain]
        u_radii = radii[uncertain]
        u_areas = areas[uncertain]

        if depth == _CONTACT_SUBDIV_MAX_DEPTH:
            leaf_chunks.append(u_tris)
            active = np.empty((0, 3, 3), dtype=np.float64)
            break

        # Stop refining triangles that are already fine enough; keep subdividing coarse straddlers.
        need_refine = (u_radii > r_target) & (u_areas > _CONTACT_MIN_LEAF_AREA_MM2)
        if np.any(~need_refine):
            leaf_chunks.append(u_tris[~need_refine])

        refine_tris = u_tris[need_refine]
        refine_areas = u_areas[need_refine]
        if len(refine_tris) == 0:
            active = np.empty((0, 3, 3), dtype=np.float64)
            break

        max_split = _CONTACT_MAX_ACTIVE_TRIS // 4
        if len(refine_tris) > max_split:
            # Respect memory/time budget by refining the largest-area straddlers and clipping the rest.
            split_idx = len(refine_tris) - max_split
            part = np.argpartition(refine_areas, split_idx)
            leaf_chunks.append(refine_tris[part[:split_idx]])
            refine_tris = refine_tris[part[split_idx:]]

        active, _ = _subdivide_triangles_1to4(refine_tris)

    if len(active) > 0:
        leaf_chunks.append(active)

    # Evaluate all leaf boundary triangles via exact linear level-set clipping.
    if leaf_chunks:
        leaves = np.concatenate(leaf_chunks, axis=0)
        v0 = leaves[:, 0, :]
        v1 = leaves[:, 1, :]
        v2 = leaves[:, 2, :]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

        all_verts = leaves.reshape(-1, 3)
        clean_verts = all_verts.copy()
        clean_verts[clean_verts == 0.0] = 0.0
        uniq_verts, inv = np.unique(clean_verts, axis=0, return_inverse=True)
        uniq_sd, _, _ = other.signed_distances(uniq_verts)
        tri_sd = uniq_sd[inv].reshape(-1, 3)

        fracs = _marching_triangles_contact_fraction(tri_sd[:, 0], tri_sd[:, 1], tri_sd[:, 2], tol_eff)
        area_acc += float(np.sum(areas * fracs))

    return float(min(max(area_acc, 0.0), total_crown_area))


def _closest_features(accel_a, accel_b):
    """Closest vertex/face or edge/edge pair (crossing interiors handled separately)."""
    #    min(V_A -> F_B, V_B -> F_A, E_A <-> E_B).
    d_ab, proj_b_from_a = accel_b.closest_points(accel_a.used_vertices)
    idx_ab = int(np.argmin(d_ab))
    best_dist = float(d_ab[idx_ab])
    best_crown_pt = accel_a.used_vertices[idx_ab].copy()
    best_other_pt = proj_b_from_a[idx_ab].copy()

    d_ba, proj_a_from_b = accel_a.closest_points(accel_b.used_vertices)
    idx_ba = int(np.argmin(d_ba))
    if float(d_ba[idx_ba]) < best_dist:
        best_dist = float(d_ba[idx_ba])
        best_crown_pt = proj_a_from_b[idx_ba].copy()
        best_other_pt = accel_b.used_vertices[idx_ba].copy()

    best_d2_edge, edge_pa, edge_pb = _min_edge_to_edge(accel_a, accel_b, best_dist * best_dist)
    if edge_pa is not None and edge_pb is not None:
        edge_dist = float(np.sqrt(max(best_d2_edge, 0.0)))
        if edge_dist < best_dist:
            best_dist = edge_dist
            best_crown_pt = edge_pa
            best_other_pt = edge_pb

    return best_dist, best_crown_pt, best_other_pt


def _surface_distance_mm(a, b):
    """Unsigned triangle separation, including edge-through-face on open meshes."""
    if _surface_crossing(a, b, include_touch=True):
        return 0.0
    distance, _, _ = _closest_features(a, b)
    if not np.isfinite(distance):
        raise CrownError("Nonfinite surface separation")
    return 0.0 if distance <= _ZERO_DIST_EPS else distance


def _compute_contact_validated(
    crown_v: np.ndarray,
    crown_f: np.ndarray,
    other_v: np.ndarray,
    other_f: np.ndarray,
    tol: float,
) -> ContactResult:
    """Core two-sided signed distance + contact area on already-validated closed outward meshes."""
    accel_a = _MeshQueryAccel(crown_v, crown_f)
    accel_b = _MeshQueryAccel(other_v, other_f)

    best_dist, best_crown_pt, best_other_pt = _closest_features(accel_a, accel_b)

    # 2. Exact two-sided SE(3)-invariant penetration depth via 1-Lipschitz triangle BnB.
    ov_min = np.maximum(accel_a.bbox_min, accel_b.bbox_min)
    ov_max = np.minimum(accel_a.bbox_max, accel_b.bbox_max)
    aabbs_overlap = bool(np.all(ov_min < ov_max))

    max_pen = 0.0
    pen_crown_pt: np.ndarray | None = None
    pen_other_pt: np.ndarray | None = None

    if aabbs_overlap:
        confirmed_overlap: bool | None = None
        try:
            confirmed_overlap = _overlaps(accel_a, accel_b, ())
        except CrownError:
            confirmed_overlap = None

        if confirmed_overlap is not False:
            # Symmetric two-sided vertex+centroid seed before BnB so coplanar faces on one
            # side immediately benefit from deep interior witnesses on the opposite side.
            for src_s, dst_s, swap_out in ((accel_a, accel_b, False), (accel_b, accel_a, True)):
                seed_pts = np.vstack((src_s.used_vertices, src_s.centroids))
                in_b = np.all((seed_pts > dst_s.bbox_min) & (seed_pts < dst_s.bbox_max), axis=1)
                if np.any(in_b):
                    cand_s = seed_pts[in_b]
                    sd_s, cl_s, inside_s, _ = dst_s.signed_distances_with_tri(cand_s)
                    if np.any(inside_s):
                        in_idx = np.nonzero(inside_s)[0]
                        depths_s = -sd_s[in_idx]
                        ks = int(np.argmax(depths_s))
                        d_s = float(depths_s[ks])
                        if d_s > max_pen:
                            max_pen = d_s
                            if swap_out:
                                pen_crown_pt = cl_s[in_idx[ks]].copy()
                                pen_other_pt = cand_s[in_idx[ks]].copy()
                            else:
                                pen_crown_pt = cand_s[in_idx[ks]].copy()
                                pen_other_pt = cl_s[in_idx[ks]].copy()

            # Side 1: crown surface points strictly inside other solid.
            depth_a, src_a, dst_b = _max_penetration_bnb(accel_a, accel_b, initial_depth=max_pen)
            if depth_a > max_pen and src_a is not None and dst_b is not None:
                max_pen = depth_a
                pen_crown_pt = src_a
                pen_other_pt = dst_b

            # Side 2: other surface points strictly inside crown solid (pruned against Side 1 best).
            depth_b, src_b, dst_a = _max_penetration_bnb(accel_b, accel_a, initial_depth=max_pen)
            if depth_b > max_pen and src_b is not None and dst_a is not None:
                max_pen = depth_b
                pen_crown_pt = dst_a
                pen_other_pt = src_b

            if confirmed_overlap is True and max_pen <= _ZERO_DIST_EPS:
                raise CrownError("Interpenetrating meshes with indeterminate penetration depth")

    if max_pen > _ZERO_DIST_EPS and pen_crown_pt is not None and pen_other_pt is not None:
        penetrating = True
        min_signed = -max_pen
        max_penetration = max_pen
        witness_crown = pen_crown_pt
        witness_other = pen_other_pt
    else:
        penetrating = False
        min_signed = 0.0 if best_dist <= _ZERO_DIST_EPS else best_dist
        max_penetration = 0.0
        witness_crown = best_crown_pt
        witness_other = best_other_pt

    # 3. Contact patch area on crown where signed_distance(p, other) <= tol.
    if (not penetrating) and (min_signed > tol + _CONTACT_AREA_EPS):
        contact_area = 0.0
    else:
        contact_area = _compute_contact_area_mm2(accel_a, accel_b, tol)

    return ContactResult(
        min_signed_distance_mm=float(min_signed),
        max_penetration_mm=float(max_penetration),
        penetrating=penetrating,
        closest_crown_point_lps=(
            float(witness_crown[0]),
            float(witness_crown[1]),
            float(witness_crown[2]),
        ),
        closest_other_point_lps=(
            float(witness_other[0]),
            float(witness_other[1]),
            float(witness_other[2]),
        ),
        contact_area_mm2=float(contact_area),
        frame="CBCT_LPS",
    )


# ===========================================================================
# Public API
# ===========================================================================


def generate_virtual_crown(
    spec: VirtualCrownSpec, *, reference_center_lps: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a closed, watertight virtual crown mesh in ``CBCT_LPS`` (mm).

    Validates ``spec`` fail-closed (raising ``CrownError`` on any invalid field)
    and returns ``(vertices, faces)`` with ``vertices`` float64 ``(N, 3)`` and
    ``faces`` int64 ``(M, 3)``, closed watertight 2-manifold with outward normals
    (``V - E + F == 2``, positive signed volume), passing ``ivn.mesh_qc.check_mesh``,
    centered at ``spec.center_lps`` with exact extents ``(spec.buccolingual_mm,
    spec.mesiodistal_mm, spec.height_mm)`` along the local right-handed
    orthonormal frame ``(b_hat, m_hat, a_hat)``.

    For a proposed repositioning, pass the original center as
    ``reference_center_lps``. For direct generation the target is the center
    requested by the caller. The observed size guard never rescales a crown.
    """
    from .crown_eval import check_generated_crown

    center, b_hat, m_hat, a_hat, bl_mm, md_mm, h_mm = _validate_spec(spec)

    nx = 8
    ny = 8
    nz = 4
    us = np.linspace(-1.0, 1.0, nx + 1, dtype=np.float64)
    vs = np.linspace(-1.0, 1.0, ny + 1, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, nz + 1, dtype=np.float64)

    half_bl = 0.5 * bl_mm
    half_md = 0.5 * md_mm
    half_h = 0.5 * h_mm

    # Local frame: u along b_hat, v along m_hat, w along a_hat (platform -> apex).
    # Occlusal surface is at w = -half_h (along -a_hat) with a gentle dome peaking at (0, 0, -half_h);
    # cervical base is flat at w = +half_h with a slight anatomical cervical taper.
    local_verts: list[list[float]] = []
    idx_map: dict[tuple[int, int, int], int] = {}

    for i in range(nx + 1):
        u_n = float(us[i])
        for j in range(ny + 1):
            v_n = float(vs[j])
            w_occ = -half_h + 0.08 * h_mm * (u_n * u_n + v_n * v_n)
            for k in range(nz + 1):
                if i not in (0, nx) and j not in (0, ny) and k not in (0, nz):
                    continue
                t = float(ts[k])
                taper = 1.0 - 0.10 * t * t
                u = u_n * half_bl * taper
                v = v_n * half_md * taper
                # Preserve the exact cervical plane at t=1. Cancellation in
                # interpolation can otherwise move a boundary by one ULP.
                w = half_h if k == nz else w_occ + t * (half_h - w_occ)
                idx_map[(i, j, k)] = len(local_verts)
                local_verts.append([u, v, w])

    faces_list: list[list[int]] = []

    def _add_quad(p0: int, p1: int, p2: int, p3: int) -> None:
        faces_list.append([p0, p1, p2])
        faces_list.append([p0, p2, p3])

    # Cervical face (k = nz, outward +w = +a_hat): (+u) x (+v) = +w
    for i in range(nx):
        for j in range(ny):
            _add_quad(
                idx_map[(i, j, nz)],
                idx_map[(i + 1, j, nz)],
                idx_map[(i + 1, j + 1, nz)],
                idx_map[(i, j + 1, nz)],
            )

    # Occlusal face (k = 0, outward -w = -a_hat): (+v) x (+u) = -w
    for i in range(nx):
        for j in range(ny):
            _add_quad(
                idx_map[(i, j, 0)],
                idx_map[(i, j + 1, 0)],
                idx_map[(i + 1, j + 1, 0)],
                idx_map[(i + 1, j, 0)],
            )

    # -v side wall (j = 0, outward -v = -m_hat): (+u) x (+w) = -v
    for i in range(nx):
        for k in range(nz):
            _add_quad(
                idx_map[(i, 0, k)],
                idx_map[(i + 1, 0, k)],
                idx_map[(i + 1, 0, k + 1)],
                idx_map[(i, 0, k + 1)],
            )

    # +v side wall (j = ny, outward +v = +m_hat): (+w) x (+u) = +v
    for i in range(nx):
        for k in range(nz):
            _add_quad(
                idx_map[(i, ny, k)],
                idx_map[(i, ny, k + 1)],
                idx_map[(i + 1, ny, k + 1)],
                idx_map[(i + 1, ny, k)],
            )

    # -u side wall (i = 0, outward -u = -b_hat): (+w) x (+v) = -u
    for j in range(ny):
        for k in range(nz):
            _add_quad(
                idx_map[(0, j, k)],
                idx_map[(0, j, k + 1)],
                idx_map[(0, j + 1, k + 1)],
                idx_map[(0, j + 1, k)],
            )

    # +u side wall (i = nx, outward +u = +b_hat): (+v) x (+w) = +u
    for j in range(ny):
        for k in range(nz):
            _add_quad(
                idx_map[(nx, j, k)],
                idx_map[(nx, j + 1, k)],
                idx_map[(nx, j + 1, k + 1)],
                idx_map[(nx, j, k + 1)],
            )

    # Proper rotation R = [b_hat, m_hat, a_hat] (det = +1) preserves outward winding.
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((b_hat, m_hat, a_hat))
    pose[:3, 3] = center
    try:
        assert_rigid(pose, name="generated_crown")
    except FrameError as exc:
        raise CrownError(str(exc)) from exc
    rot = pose[:3, :3]
    local_arr = np.asarray(local_verts, dtype=np.float64)
    # Check actual extrema before rotation: a world AABB depends on pose,
    # and projecting back would lose precision at inclusive preset limits.
    lo, hi = local_arr.min(axis=0), local_arr.max(axis=0)
    generated_center = center + rot @ ((lo + hi) * 0.5)
    check_generated_crown(hi - lo, generated_center,
                          center if reference_center_lps is None else reference_center_lps)
    vertices = np.ascontiguousarray(local_arr @ rot.T + center[None, :], dtype=np.float64)
    vertices[vertices == 0.0] = 0.0
    faces = np.ascontiguousarray(faces_list, dtype=np.int64)

    # Self-check via QC fail-closed invariant.
    _validate_closed_outward_mesh(vertices, faces, role="generated_crown")
    return vertices, faces


def signed_distance_mesh_to_mesh(
    crown_vertices: np.ndarray,
    crown_faces: np.ndarray,
    other_vertices: np.ndarray,
    other_faces: np.ndarray,
    *,
    contact_tolerance_mm: float,
) -> ContactResult:
    """Compute two-sided signed distance between two closed watertight meshes in ``CBCT_LPS`` (mm).

    ``contact_tolerance_mm`` is a mandatory keyword-only parameter (no default,
    ``THAM_SO_MO``). Both meshes are strictly validated via ``ivn.mesh_qc.check_mesh``,
    watertightness, consistent orientation, and outward normals; any failure raises
    ``CrownError``.
    """
    tol = _validate_finite_float(
        "contact_tolerance_mm",
        contact_tolerance_mm,
        min_value=0.0,
        strict_min=False,
    )
    crown_v, crown_f, _ = _validate_closed_outward_mesh(crown_vertices, crown_faces, role="crown")
    other_v, other_f, _ = _validate_closed_outward_mesh(other_vertices, other_faces, role="other")
    return _compute_contact_validated(crown_v, crown_f, other_v, other_f, tol)


def _load_and_validate_mesh_role(
    mesh_path: str | os.PathLike[str] | PurePath,
    *,
    role: str,
    min_size_mm: float,
    max_size_mm: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    try:
        verts, faces = load_mesh(mesh_path)
    except (MeshIOError, OSError, TypeError, ValueError) as exc:
        raise CrownError(f"Failed to load {role} mesh from {mesh_path!r}: {exc}") from exc

    v, f, qc = _validate_closed_outward_mesh(verts, faces, role=role)

    try:
        unit = check_units(v, min_extent_mm=min_size_mm, max_extent_mm=max_size_mm)
    except (MeshError, TypeError, ValueError) as exc:
        raise CrownError(f"{role} mesh failed unit/size check [{min_size_mm}, {max_size_mm}] mm: {exc}") from exc
    if unit != "mm":
        raise CrownError(f"{role} mesh expected units 'mm', got {unit!r}")

    return v, f, qc


def required_thickness(d_margin_mm, normal_dot_axis, *, margin_mm, wall_mm, occlusal_mm, ramp_mm):
    """DentCraft 70882f9 crown.rs target at inner samples (mm), before material floor."""
    from .crown_bottom import smoothstep_s

    margin, wall, occlusal, ramp = (
        _validate_finite_float(name, value, min_value=0, strict_min=True)
        for name, value in (("margin_mm", margin_mm), ("wall_mm", wall_mm),
                            ("occlusal_mm", occlusal_mm), ("ramp_mm", ramp_mm))
    )
    d, dot = np.asarray(d_margin_mm), np.asarray(normal_dot_axis)
    if (d.dtype.kind not in "iuf" or dot.dtype.kind not in "iuf" or not d.size or not dot.size
            or not np.isfinite(d).all() or not np.isfinite(dot).all() or np.any(d < 0)
            or np.any(dot < -1 - 1e-12) or np.any(dot > 1 + 1e-12)):
        raise CrownError("Expected finite nonnegative distances and unit-vector dot products")
    try:
        full = wall + (occlusal - wall) * smoothstep_s(np.clip(2.0 * dot, 0, 1))
        return margin + (full - margin) * smoothstep_s(np.clip(d / ramp, 0, 1))
    except ValueError as exc:
        raise CrownError("Incompatible thickness sample shapes") from exc


@dataclass(frozen=True)
class CollisionSettings:
    """Fixed inner samples and direction toward the antagonist, in CBCT_LPS (mm).

    R-08 CAD 0x180105200 algorithm steps. The shrink direction defaults to
    BSR X. Pass the local mesiodistal direction for an oriented restoration.
    Algorithmic bounds, not material or clinical criteria: DentCraft max_move
    (1 mm) and an IVN relative cap (10% of input span, also for small crowns).
    Supply a ThicknessProfile to identify the actual fixed cervical line.
    An ambiguous basal surface requires an explicit profile for deformation.
    """
    direction_lps: Any
    inner_wall_lps: Any
    config: CrownEvalConfig
    profile: ThicknessProfile | None = None
    mesiodistal_lps: Any = None
    max_iterations: int = 1000
    max_move_mm: float = 1.0
    max_shrink_fraction: float = 0.1
    cervical_join: CervicalJoin | None = None


@dataclass(frozen=True)
class CollisionResult:
    vertices_lps: np.ndarray
    faces: np.ndarray
    modes: tuple[int, ...]
    min_sampled_wall_mm: float
    status: str = "ESTIMATED"
    translation_mm: float = 0.0
    shrink_fraction: float = 0.0
    max_displacement_mm: float = 0.0
    # Tracked profile or conservative collar bound. After a topology
    # change include both sampled distances to the fixed reference rim.
    max_margin_displacement_mm: float = 0.0
    # Decomposition on the original vertices, before any remeshing.
    rigid_pose_lps: np.ndarray | None = None
    local_deformation_lps: np.ndarray | None = None
    original_margin_lps: np.ndarray | None = None
    join_audit: JoinAudit | None = None


def _unit_direction(value, name):
    vector = _validate_vec3(name, value)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < _MIN_VECTOR_NORM:
        raise CrownError(f"{name} has no usable direction")
    return vector / norm


def _collision_candidates(mesh, other):
    """BVH over triangle boxes in KD order. Leaves retain the original face IDs."""
    ids = np.flatnonzero(np.all((mesh.tri_min <= other.bbox_max)
                               & (mesh.tri_max >= other.bbox_min), axis=1))
    ids = ids[cKDTree(mesh.centroids[ids]).indices]
    lo, hi = mesh.tri_min[ids], mesh.tri_max[ids]
    levels = [(lo, hi)]
    while len(lo) > 1:
        starts = np.arange(0, len(lo), 2)
        lo, hi = np.minimum.reduceat(lo, starts), np.maximum.reduceat(hi, starts)
        levels.append((lo, hi))
    return ids, levels


def _box_pairs(a, b):
    """Descend both hierarchies in bounded NumPy batches, pruning disjoint pairs."""
    ai, al = _collision_candidates(a, b)
    bi, bl = _collision_candidates(b, a)
    if not len(ai) or not len(bi):
        return
    stack = [(len(al) - 1, len(bl) - 1, np.zeros(1, int), np.zeros(1, int))]
    while stack:
        i, j, u, v = stack.pop()
        amin, amax = al[i]
        bmin, bmax = bl[j]
        keep = np.all((amin[u] <= bmax[v]) & (bmin[v] <= amax[u]), axis=1)
        if not keep.any():
            continue
        u, v = u[keep], v[keep]
        if i == j == 0:
            yield ai[u], bi[v]
            continue
        # Split one level at a time so the candidate array grows by at most 2x.
        if i >= j:
            i -= 1
            u, v = (2 * u[:, None] + [0, 1]).ravel(), v.repeat(2)
            valid = u < len(al[i][0])
        else:
            j -= 1
            u, v = u.repeat(2), (2 * v[:, None] + [0, 1]).ravel()
            valid = v < len(bl[j][0])
        u, v = u[valid], v[valid]
        for start in range(0, len(u), _PAIR_BATCH_TARGET):
            stack.append((i, j, u[start:start + _PAIR_BATCH_TARGET], v[start:start + _PAIR_BATCH_TARGET]))


def _coplanar_overlap(ta, tb, na, nb, *, include_touch=False):
    """Separating-edge test on the common plane."""
    overlap = np.ones(len(ta), dtype=bool)
    for src, dst, normals in ((ta, tb, na), (tb, ta, nb)):
        for k in range(3):
            edge = src[:, (k + 1) % 3] - src[:, k]
            inward = np.cross(normals, edge)
            offset = np.einsum("ijk,ik->ij", dst - src[:, k:k + 1], inward)
            eps = _ZERO_DIST_EPS * np.linalg.norm(edge, axis=1)
            overlap &= offset.max(axis=1) >= -eps if include_touch else offset.max(axis=1) > eps
    return overlap


@dataclass
class _BoundaryFaces:
    first: np.ndarray
    second: np.ndarray
    patch_axis: np.ndarray | None = None
    pairs: list[tuple[int, int]] = field(default_factory=list)
    all_pairs: list[tuple[int, int]] = field(default_factory=list)


def _surface_crossing(a, b, boundary=None, *, include_touch=False, shared_indices=False):
    """True for proven overlap, False for disjoint surfaces, None for boundary candidates.

    For a stitched mesh allow only the common simplex of incident triangles.
    Both query objects must use the same vertex table in this mode.
    """
    ambiguous = False
    eps = _ZERO_DIST_EPS
    for i, j in _box_pairs(a, b):
        if shared_indices:
            shared = (a.faces[i, :, None] == b.faces[j, None, :]).sum(axis=(1, 2))
            # The band is queried against the whole mesh, including itself.
            i, j, shared = i[shared < 3], j[shared < 3], shared[shared < 3]
            if not len(i):
                continue
        ta, tb = a.vertices[a.faces[i]], b.vertices[b.faces[j]]
        na, nb = a.unit_normals[i], b.unit_normals[j]
        da = np.einsum("ijk,ik->ij", ta - tb[:, :1], nb)
        db = np.einsum("ijk,ik->ij", tb - ta[:, :1], na)
        lo = np.maximum(da.min(axis=1), db.min(axis=1))
        hi = np.minimum(da.max(axis=1), db.max(axis=1))
        possible = (lo <= eps) & (hi >= -eps)
        direction = np.cross(na, nb)
        norm = np.linalg.norm(direction, axis=1)
        # Same outward normals and positive common area imply shared interior
        # just behind the patch, even with different triangulations.
        flat = np.flatnonzero(possible & (norm <= eps) & (np.abs(da).max(axis=1) <= eps)
                              & (np.abs(db).max(axis=1) <= eps))
        if len(flat):
            if include_touch:
                unrelated = flat[shared[flat] == 0] if shared_indices else flat
                if len(unrelated) and _coplanar_overlap(
                        ta[unrelated], tb[unrelated], na[unrelated], nb[unrelated], include_touch=True).any():
                    return True
            touch_flat = _coplanar_overlap(ta[flat], tb[flat], na[flat], nb[flat], include_touch=True)
            possible[flat[~touch_flat]] = False
            flat_touch = flat[touch_flat]
            if len(flat_touch):
                patch = flat_touch[_coplanar_overlap(ta[flat_touch], tb[flat_touch], na[flat_touch], nb[flat_touch])]
                if len(patch) and (include_touch or np.any(np.einsum("ij,ij->i", na[patch], nb[patch]) > 0)):
                    return True
                if boundary is not None:
                    # An opposing plane can support edge contacts too. Prefer a
                    # positive-area patch when one is available.
                    if len(patch):
                        boundary.patch_axis = na[patch[0]].copy()
                    elif boundary.patch_axis is None:
                        opposed = flat_touch[np.einsum("ij,ij->i", na[flat_touch], nb[flat_touch]) < 0]
                        if len(opposed):
                            boundary.patch_axis = na[opposed[0]].copy()
        if not possible.any():
            continue
        cut = possible & (norm > eps)
        if cut.any():
            line = direction[cut] / norm[cut, None]
            a0, a1 = _plane_cut_interval(*ta[cut].transpose(1, 0, 2), *da[cut].T, line, eps)
            b0, b1 = _plane_cut_interval(*tb[cut].transpose(1, 0, 2), *db[cut].T, line, eps)
            length = np.minimum(a1, b1) - np.maximum(a0, b0)
            if include_touch:
                if not shared_indices and np.any(length >= -eps):
                    return True
                if shared_indices:
                    # Non-coplanar triangles sharing an edge meet only there.
                    # At a common vertex a positive-length cut is a crossing.
                    common = shared[cut]
                    if np.any(((common == 0) & (length >= -eps)) | ((common == 1) & (length > eps))):
                        return True
                    continue
            if np.any((length > eps) & (lo[cut] < -eps) & (hi[cut] > eps)):
                return True
            possible[cut] = length >= -eps
        if possible.any():
            ambiguous = True
            if boundary is not None:
                ia, ib = i[possible], j[possible]
                boundary.first[ia] = True
                boundary.second[ib] = True
                remaining = _BOUNDARY_PAIR_LIMIT - len(boundary.pairs)
                if remaining > 0:
                    boundary.pairs.extend(zip(ia[:remaining], ib[:remaining]))
                rem_all = 4096 - len(boundary.all_pairs)
                if rem_all > 0:
                    boundary.all_pairs.extend(zip(ia[:rem_all], ib[:rem_all]))
    return None if ambiguous else False


def _vertex_components(f, n_vertices):
    graph = csr_matrix((np.ones(2 * len(f), np.uint8),
                        (f[:, 0].repeat(2), f[:, 1:].ravel())),
                       shape=(n_vertices, n_vertices))
    _, labels = connected_components(graph, directed=False)
    return labels


def _faces_inside(src, dst):
    # Only valid after proving the surfaces disjoint. Winding is constant
    # on each connected shell, so one representative per shell suffices.
    labels = _vertex_components(src.faces, len(src.vertices))
    _, first, inverse = np.unique(labels[src.faces[:, 0]], return_index=True, return_inverse=True)
    points = src.vertices[src.faces[first, 0]]
    winding = dst.winding_numbers(points)
    if not np.isfinite(winding).all():
        raise CrownError("Indeterminate shell containment")
    return winding[inverse] > 0.5


def _contains_shell(src, dst):
    return bool(_faces_inside(src, dst).any())


def _boundary_edge_axes(a, b, pairs):
    """Try only edges from the same BVH candidate pair, after the face tests."""
    def directions(mesh, face):
        tri = mesh.vertices[mesh.faces[face]]
        edges = np.roll(tri, -1, axis=0) - tri
        lengths = np.linalg.norm(edges, axis=1)
        valid = lengths > _ZERO_DIST_EPS
        return edges[valid] / lengths[valid, None]

    for i, j in pairs:
        ea, eb = directions(a, i), directions(b, j)
        yield from np.cross(ea[:, None, :], eb[None, :, :]).reshape(-1, 3)


def _same_mesh_cone_axes(mesh, face_ids):
    """Convex-hull cone normals from pairs of edges in a small boundary vertex star."""
    if len(face_ids) < 2 or len(face_ids) > 16:
        return
    tris = mesh.vertices[mesh.faces[face_ids]]
    edges = (np.roll(tris, -1, axis=1) - tris).reshape(-1, 3)
    lengths = np.linalg.norm(edges, axis=1)
    edges = edges[lengths > _ZERO_DIST_EPS] / lengths[lengths > _ZERO_DIST_EPS, None]
    if len(edges) >= 2:
        yield from np.cross(edges[:, None, :], edges[None, :, :]).reshape(-1, 3)


def _non_boundary_shell_inside(src, dst, boundary_mask) -> bool:
    """Check whether any connected shell of ``src`` devoid of boundary contacts lies inside ``dst``."""
    labels = _vertex_components(src.faces, len(src.vertices))
    face_comp = labels[src.faces[:, 0]]
    all_comps, first_idx = np.unique(face_comp, return_index=True)
    touched = np.unique(face_comp[boundary_mask]) if np.any(boundary_mask) else np.empty(0, dtype=face_comp.dtype)
    untouched = ~np.isin(all_comps, touched)
    if not np.any(untouched):
        return False
    pts = src.vertices[src.faces[first_idx[untouched], 0]]
    winding = dst.winding_numbers(pts)
    if not np.isfinite(winding).all():
        raise CrownError("Indeterminate shell containment")
    return bool(np.any(winding > 0.5))


def _cluster_obb_frame(pts_cluster: np.ndarray, normal_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return an SO(3)-equivariant local frame ``(p0, R)`` (rows of ``R`` are orthonormal axes)."""
    p0 = pts_cluster.mean(axis=0)
    rel = pts_cluster - p0
    nh_norm = float(np.linalg.norm(normal_hint))
    if np.isfinite(nh_norm) and nh_norm > _MIN_VECTOR_NORM:
        e3 = normal_hint / nh_norm
        proj = rel - np.outer(rel @ e3, e3)
        _, sv, vt = np.linalg.svd(proj, full_matrices=False)
        e1 = None
        if len(sv) >= 2 and sv[0] > _MIN_VECTOR_NORM and sv[0] > 1.001 * sv[1]:
            cand = vt[0] - float(np.dot(vt[0], e3)) * e3
            cn = float(np.linalg.norm(cand))
            if cn > _MIN_VECTOR_NORM:
                e1 = cand / cn
        if e1 is None:
            p_norms = np.linalg.norm(proj, axis=1)
            nz = np.flatnonzero(p_norms > _MIN_VECTOR_NORM)
            if len(nz):
                e1 = proj[nz[0]] / float(p_norms[nz[0]])
            else:
                ref = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(e3)))]
                cand = np.cross(e3, ref)
                e1 = cand / float(np.linalg.norm(cand))
        e2 = np.cross(e3, e1)
        e2 /= float(np.linalg.norm(e2))
        return p0, np.vstack((e1, e2, e3))

    _, sv, vt = np.linalg.svd(rel, full_matrices=False)
    e1 = vt[0] / float(np.linalg.norm(vt[0]))
    e2 = vt[1] - float(np.dot(vt[1], e1)) * e1
    e2 /= float(np.linalg.norm(e2))
    e3 = np.cross(e1, e2)
    return p0, np.vstack((e1, e2, e3))


_OCT_PRISM_NORMALS = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [np.sqrt(0.5), np.sqrt(0.5), 0.0],
        [np.sqrt(0.5), -np.sqrt(0.5), 0.0],
    ],
    dtype=np.float64,
)


def _clip_triangles_to_prism_local(
    tris_local: np.ndarray,
    b_lo: np.ndarray,
    b_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Sutherland-Hodgman clip of 3D triangles ``(M, 3, 3)`` against 10-plane octagonal prism."""
    verts_out: list[np.ndarray] = []
    cents_out: list[np.ndarray] = []
    planes: list[tuple[np.ndarray, float]] = []
    for k in range(len(_OCT_PRISM_NORMALS)):
        n_vec = _OCT_PRISM_NORMALS[k]
        planes.append((n_vec, float(b_lo[k])))
        planes.append((-n_vec, -float(b_hi[k])))

    for tri in tris_local:
        poly = [tri[0].copy(), tri[1].copy(), tri[2].copy()]
        for n_vec, bnd in planes:
            if not poly:
                break
            nxt: list[np.ndarray] = []
            prev = poly[-1]
            d_prev = float(np.dot(prev, n_vec)) - bnd
            in_prev = d_prev >= -_ZERO_DIST_EPS
            for curr in poly:
                d_curr = float(np.dot(curr, n_vec)) - bnd
                in_curr = d_curr >= -_ZERO_DIST_EPS
                if in_curr != in_prev:
                    denom = d_prev - d_curr
                    t = 0.5 if abs(denom) <= 0.0 else max(0.0, min(1.0, d_prev / denom))
                    pt = prev + t * (curr - prev)
                    # Project onto exact clipping hyperplane so slack is free of drift.
                    pt = pt - (float(np.dot(pt, n_vec)) - bnd) * n_vec
                    nxt.append(pt)
                if in_curr:
                    nxt.append(curr)
                prev, d_prev, in_prev = curr, d_curr, in_curr
            poly = nxt
        if poly:
            arr = np.asarray(poly, dtype=np.float64)
            verts_out.append(arr)
            cents_out.append(arr.mean(axis=0))
    if not verts_out:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.vstack(verts_out), np.asarray(cents_out, dtype=np.float64)


def _certify_clusters_separated(a, b, boundary, ia: np.ndarray, ib: np.ndarray) -> bool | None:
    """Per-cluster intrinsic octagonal-prism separating-plane certificate on BVH boundary contacts.

    Returns ``True`` if a positive interior overlap witness is found, ``False`` if every
    contact cluster is certified disjoint by an exact local separating plane and half-prism
    generalized winding check, or ``None`` if any cluster remains indeterminate.
    """
    n_a, n_b = len(ia), len(ib)
    if n_a == 0 or n_b == 0 or (n_a + n_b) > 512 or len(boundary.all_pairs) >= 4096:
        return None

    # Build connected contact clusters from vertex adjacency on each mesh + cross-mesh contact pairs.
    rows: list[int] = []
    cols: list[int] = []
    for mesh_faces, ids, offset in ((a.faces, ia, 0), (b.faces, ib, n_a)):
        v_map: dict[int, int] = {}
        for loc_idx, fid in enumerate(ids.tolist()):
            node = offset + loc_idx
            for vid in mesh_faces[fid].tolist():
                prev_node = v_map.get(vid)
                if prev_node is not None and prev_node != node:
                    rows.extend((prev_node, node))
                    cols.extend((node, prev_node))
                else:
                    v_map[vid] = node

    map_a = {int(fid): idx for idx, fid in enumerate(ia.tolist())}
    map_b = {int(fid): n_a + idx for idx, fid in enumerate(ib.tolist())}
    for fa_id, fb_id in boundary.all_pairs:
        ua = map_a.get(int(fa_id))
        vb = map_b.get(int(fb_id))
        if ua is not None and vb is not None:
            rows.extend((ua, vb))
            cols.extend((vb, ua))

    n_tot = n_a + n_b
    graph = csr_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(n_tot, n_tot),
    )
    n_clusters, comp = connected_components(graph, directed=False)

    pad_mm = 1e-3
    for cid in range(n_clusters):
        ia_k = ia[comp[:n_a] == cid]
        ib_k = ib[comp[n_a:] == cid]
        if len(ia_k) == 0 or len(ib_k) == 0:
            return None

        na_k = a.unit_normals[ia_k]
        nb_k = b.unit_normals[ib_k]
        va_bnd = a.vertices[np.unique(a.faces[ia_k])]
        vb_bnd = b.vertices[np.unique(b.faces[ib_k])]
        p0, r_mat = _cluster_obb_frame(np.vstack((va_bnd, vb_bnd)), na_k.mean(axis=0) - nb_k.mean(axis=0))

        ya_bnd = (va_bnd - p0) @ r_mat.T
        yb_bnd = (vb_bnd - p0) @ r_mat.T
        pa_proj = ya_bnd @ _OCT_PRISM_NORMALS.T
        pb_proj = yb_bnd @ _OCT_PRISM_NORMALS.T
        raw_lo = np.maximum(pa_proj.min(axis=0), pb_proj.min(axis=0))
        raw_hi = np.minimum(pa_proj.max(axis=0), pb_proj.max(axis=0))
        if np.any(raw_lo > raw_hi + _ZERO_DIST_EPS):
            # Indeterminate near-boundary sub-cluster: fall back to witness/containment check.
            return None
        b_lo = raw_lo - pad_mm
        b_hi = raw_hi + pad_mm
        lo = b_lo[:3]
        hi = b_hi[:3]

        # SO(3)-exact bounding sphere prefilter enclosing the local OBB [lo, hi].
        box_mid_world = p0 + 0.5 * (lo + hi) @ r_mat
        box_rad = 0.5 * float(np.linalg.norm(hi - lo)) + _ZERO_DIST_EPS
        fa_cand = np.flatnonzero(
            np.all((a.tri_min <= box_mid_world + box_rad) & (a.tri_max >= box_mid_world - box_rad), axis=1)
        )
        fb_cand = np.flatnonzero(
            np.all((b.tri_min <= box_mid_world + box_rad) & (b.tri_max >= box_mid_world - box_rad), axis=1)
        )
        if len(fa_cand) == 0 or len(fb_cand) == 0:
            return None

        ta_loc = (a.vertices[a.faces[fa_cand]] - p0) @ r_mat.T
        tb_loc = (b.vertices[b.faces[fb_cand]] - p0) @ r_mat.T
        ta_keep = np.all((ta_loc.min(axis=1) <= hi + _ZERO_DIST_EPS) & (ta_loc.max(axis=1) >= lo - _ZERO_DIST_EPS), axis=1)
        tb_keep = np.all((tb_loc.min(axis=1) <= hi + _ZERO_DIST_EPS) & (tb_loc.max(axis=1) >= lo - _ZERO_DIST_EPS), axis=1)
        ta_loc = ta_loc[ta_keep]
        tb_loc = tb_loc[tb_keep]
        if len(ta_loc) == 0 or len(tb_loc) == 0 or len(ta_loc) > 256 or len(tb_loc) > 256:
            return None

        va_clip_loc, ca_clip_loc = _clip_triangles_to_prism_local(ta_loc, b_lo, b_hi)
        vb_clip_loc, cb_clip_loc = _clip_triangles_to_prism_local(tb_loc, b_lo, b_hi)
        if len(va_clip_loc) == 0 or len(vb_clip_loc) == 0:
            return None

        pts_a_loc = np.vstack((va_clip_loc, ca_clip_loc))
        pts_b_loc = np.vstack((vb_clip_loc, cb_clip_loc))
        all_clip_loc = np.vstack((pts_a_loc, pts_b_loc, 0.5 * (pts_a_loc.mean(axis=0) + pts_b_loc.mean(axis=0))))
        proj_all = all_clip_loc @ _OCT_PRISM_NORMALS.T
        slacks = np.minimum(proj_all - b_lo[None, :], b_hi[None, :] - proj_all).min(axis=1)
        best_interior_idx = int(np.argmax(slacks))
        if float(slacks[best_interior_idx]) <= 1e-7:
            return None
        y_star = all_clip_loc[best_interior_idx]
        v_star_proj = y_star @ _OCT_PRISM_NORMALS.T

        ia_set = set(ia_k.tolist())
        ib_set = set(ib_k.tolist())
        cluster_pairs = [(i, j) for i, j in boundary.all_pairs if i in ia_set and j in ib_set][:64]
        cand_axes = (
            boundary.patch_axis,
            na_k.mean(axis=0) - nb_k.mean(axis=0),
            b.centroids[ib_k].mean(axis=0) - a.centroids[ia_k].mean(axis=0),
        )

        cluster_certified = False
        for direction in chain(
            cand_axes,
            na_k,
            -nb_k,
            _boundary_edge_axes(a, b, cluster_pairs),
            _same_mesh_cone_axes(a, ia_k),
            _same_mesh_cone_axes(b, ib_k),
        ):
            if direction is None:
                continue
            norm = float(np.linalg.norm(direction))
            if not np.isfinite(norm) or norm <= _ZERO_DIST_EPS:
                continue
            axis = direction / norm
            u_loc = r_mat @ axis
            u_loc_norm = float(np.linalg.norm(u_loc))
            if u_loc_norm <= _ZERO_DIST_EPS:
                continue
            u_loc = u_loc / u_loc_norm

            # Evaluate separation in p0-centered local coordinates to avoid float64 drift at ||p0|| >> 1 mm.
            pa_n = va_clip_loc @ u_loc
            pb_n = vb_clip_loc @ u_loc
            sep_ab = float(pa_n.max() - pb_n.min())
            sep_ba = float(pb_n.max() - pa_n.min())
            if min(sep_ab, sep_ba) > _ZERO_DIST_EPS:
                continue
            if sep_ba < sep_ab:
                u_loc = -u_loc
                pa_n = -pa_n
                pb_n = -pb_n

            c_rel = 0.5 * (float(pa_n.max()) + float(pb_n.min()))
            b_pos = (pts_b_loc @ u_loc) > (c_rel + _ZERO_DIST_EPS)
            if np.any(b_pos) and np.any(a.winding_numbers(p0 + pts_b_loc[b_pos] @ r_mat) > 0.5):
                return True
            a_neg = (pts_a_loc @ u_loc) < (c_rel - _ZERO_DIST_EPS)
            if np.any(a_neg) and np.any(b.winding_numbers(p0 + pts_a_loc[a_neg] @ r_mat) > 0.5):
                return True

            # Exact ray interval [t_min, t_max] of y(t) = y_star + t * u_loc inside open octagonal prism.
            alphas = _OCT_PRISM_NORMALS @ u_loc
            t_min = -np.inf
            t_max = np.inf
            margin_p = 1e-7
            for r_idx in range(len(_OCT_PRISM_NORMALS)):
                al = float(alphas[r_idx])
                if al > 1e-15:
                    t_min = max(t_min, (float(b_lo[r_idx]) + margin_p - float(v_star_proj[r_idx])) / al)
                    t_max = min(t_max, (float(b_hi[r_idx]) - margin_p - float(v_star_proj[r_idx])) / al)
                elif al < -1e-15:
                    t_min = max(t_min, (float(b_hi[r_idx]) - margin_p - float(v_star_proj[r_idx])) / al)
                    t_max = min(t_max, (float(b_lo[r_idx]) + margin_p - float(v_star_proj[r_idx])) / al)
            if not (t_min < t_max):
                continue

            t_cut = c_rel - float(np.dot(y_star, u_loc))
            if t_max <= t_cut + 2.0 * _ZERO_DIST_EPS or t_min >= t_cut - 2.0 * _ZERO_DIST_EPS:
                continue

            t_plus = 0.5 * (max(t_min, t_cut + _ZERO_DIST_EPS) + t_max)
            t_minus = 0.5 * (t_min + min(t_max, t_cut - _ZERO_DIST_EPS))
            p_plus = p0 + (y_star + t_plus * u_loc) @ r_mat
            p_minus = p0 + (y_star + t_minus * u_loc) @ r_mat

            wa = float(a.winding_numbers(p_plus[None, :])[0])
            wb = float(b.winding_numbers(p_minus[None, :])[0])
            if not (np.isfinite(wa) and np.isfinite(wb)):
                continue
            if wa > 0.5 and float(b.winding_numbers(p_plus[None, :])[0]) > 0.5:
                return True
            if wb > 0.5 and float(a.winding_numbers(p_minus[None, :])[0]) > 0.5:
                return True
            if wa <= 0.5 and wb <= 0.5:
                cluster_certified = True
                break

        if not cluster_certified:
            return None

    return False


def _boundary_overlap(a, b, boundary):
    """Certify a separating plane or find an interior witness at BVH boundary faces.

    Local normals and edge pairs propose directions only. Separation must
    hold on both whole meshes. A missed witness can never certify clearance.
    """
    ia, ib = np.flatnonzero(boundary.first), np.flatnonzero(boundary.second)
    na, nb = a.unit_normals[ia], b.unit_normals[ib]
    # A vertex touching a face can have asymmetric incident normals. Try the
    # actual supporting face from either operand, independent of triangulation.
    axes = (boundary.patch_axis, na.mean(axis=0) - nb.mean(axis=0),
            b.used_vertices.mean(axis=0) - a.used_vertices.mean(axis=0))
    for direction in chain(axes, na, -nb, _boundary_edge_axes(a, b, boundary.pairs)):
        if direction is None:
            continue
        norm = np.linalg.norm(direction)
        if norm > _ZERO_DIST_EPS:
            axis = direction / norm
            # Edge orientation is arbitrary, so either projection can come first.
            pa, pb = a.used_vertices @ axis, b.used_vertices @ axis
            if min(pa.max() - pb.min(), pb.max() - pa.min()) <= _ZERO_DIST_EPS:
                return False

    # Before any local separating-plane certificate, rule out completely nested shells
    # that have zero boundary contact faces.
    if _non_boundary_shell_inside(a, b, boundary.first) or _non_boundary_shell_inside(b, a, boundary.second):
        return True

    # Seek a local separating plane on the AABB-overlapping sub-surfaces (handles
    # non-convex tangent contacts such as a deformed crown with frozen cervical collar).
    # Theorem: if S_A cap BBox(B) <= c <= S_B cap BBox(A), any open overlap U must
    # contain at least one vertex/centroid of B_near on the '+' side inside A, or of
    # A_near on the '-' side inside B.
    a_ov = np.all((a.tri_min <= b.bbox_max + _ZERO_DIST_EPS) & (a.tri_max >= b.bbox_min - _ZERO_DIST_EPS), axis=1)
    b_ov = np.all((b.tri_min <= a.bbox_max + _ZERO_DIST_EPS) & (b.tri_max >= a.bbox_min - _ZERO_DIST_EPS), axis=1)
    if a_ov.any() and b_ov.any():
        va_near = a.vertices[np.unique(a.faces[a_ov])]
        vb_near = b.vertices[np.unique(b.faces[b_ov])]
        ca_near = a.centroids[a_ov]
        cb_near = b.centroids[b_ov]
        for direction in chain(axes, na, -nb, _boundary_edge_axes(a, b, boundary.pairs)):
            if direction is None:
                continue
            norm = np.linalg.norm(direction)
            if norm <= _ZERO_DIST_EPS:
                continue
            axis = direction / norm
            pa_n = va_near @ axis
            pb_n = vb_near @ axis
            sep_ab = pa_n.max() - pb_n.min()
            sep_ba = pb_n.max() - pa_n.min()
            if min(sep_ab, sep_ba) <= _ZERO_DIST_EPS:
                if sep_ba < sep_ab:
                    axis = -axis
                    pa_n = -pa_n
                    pb_n = -pb_n
                c_plane = 0.5 * (float(pa_n.max()) + float(pb_n.min()))
                pts_b = np.vstack((vb_near, cb_near))
                b_pos = (pts_b @ axis) > (c_plane + _ZERO_DIST_EPS)
                if np.any(b_pos) and np.any(a.winding_numbers(pts_b[b_pos]) > 0.5):
                    return True
                pts_a = np.vstack((va_near, ca_near))
                a_neg = (pts_a @ axis) < (c_plane - _ZERO_DIST_EPS)
                if np.any(a_neg) and np.any(b.winding_numbers(pts_a[a_neg]) > 0.5):
                    return True
                return False

    # Multi-tooth arch / rotated concave contact fallback: certify each connected contact
    # cluster inside its own intrinsic SO(3)-equivariant clipped OBB via half-box winding.
    cluster_cert = _certify_clusters_separated(a, b, boundary, ia, ib)
    if cluster_cert is not None:
        return cluster_cert

    # Seek a positive witness across all BVH boundary candidate faces (prioritized
    # by proximity to the opposite surface, not just one triangle near the global
    # centroid, so concave multi-point occlusal contacts are never missed).
    max_faces = max(_BOUNDARY_PAIR_LIMIT * 4, 128)
    for src, dst, ids in ((a, b, ia), (b, a, ib)):
        if not len(ids):
            continue
        sub_ids = ids
        if len(sub_ids) > max_faces:
            surf_d = dst._ub_tree.query(src.centroids[sub_ids], k=1)[0]
            order = np.argsort(surf_d)
            sub_ids = sub_ids[order[:max_faces]]
        tri_v = src.vertices[src.faces[sub_ids]]
        mids = 0.5 * (tri_v + np.roll(tri_v, -1, axis=1))
        points = np.vstack((
            src.vertices[np.unique(src.faces[sub_ids])],
            src.centroids[sub_ids],
            mids.reshape(-1, 3),
        ))
        if dst.signed_distances(points)[2].any():
            return True
    raise CrownError("Indeterminate boundary contact between crown surfaces")


def _overlaps(a, b, local_axes):
    """Two-sided containment and edge/face penetration, including hidden neighbours."""
    if np.any(a.bbox_max <= b.bbox_min) or np.any(b.bbox_max <= a.bbox_min):
        return False
    # A support plane also certifies separation for tilted, coplanar faces.
    # Reuse the mesh query's numerical zero, never the clinical contact band.
    for axis in local_axes:
        pa, pb = a.used_vertices @ axis, b.used_vertices @ axis
        if min(pa.max() - pb.min(), pb.max() - pa.min()) <= _ZERO_DIST_EPS:
            return False
    if np.array_equal(a.faces, b.faces) and np.array_equal(a.vertices, b.vertices):
        return True
    boundary = _BoundaryFaces(np.zeros(len(a.faces), bool), np.zeros(len(b.faces), bool))
    crossing = _surface_crossing(a, b, boundary)
    if crossing is not None:
        return crossing or _contains_shell(a, b) or _contains_shell(b, a)
    return _boundary_overlap(a, b, boundary)


def _cervical_weights(mesh, axis, settings):
    """Return blend weights and independent vertices to audit without a profile."""
    from .crown_bottom import smoothstep_s

    wall = np.asarray(settings.inner_wall_lps, dtype=float)
    collar = None
    if settings.profile is not None:
        profile = settings.profile
        axis = _unit_direction(profile.occlusal_direction_lps, "occlusal direction")
        # Freeze the entire collar through the most occlusal margin point.
        level = (np.asarray(profile.margin_lps) @ axis).max()
        ramp = profile.ramp_mm
    elif len(wall) >= 3 and np.linalg.matrix_rank(wall - wall[0]) >= 2:
        # Intaglio samples can include the ceiling. Estimate the collar from
        # the outer envelope instead, protecting one wall thickness at its foot.
        ramp = settings.config.min_wall_mm
        level = (mesh.used_vertices @ axis).min() + ramp
    else:
        # Sparse probes cannot define a collar. Bound the whole surface by
        # the configured seal tolerance instead.
        return None, mesh.used_vertex_indices
    height = mesh.vertices @ axis - level
    height[height <= _ZERO_DIST_EPS] = 0
    if settings.profile is None:
        # A detached downward patch may be a bevel, a second floor or a
        # base missed because a spike lowered the minimum. Do not guess.
        axial = mesh.unit_normals @ axis
        basal = mesh.faces[axial < -np.sqrt(0.5)]
        labels = _vertex_components(basal, len(height))
        if not len(basal) or not np.isin(labels[basal[:, 0]], labels[height == 0]).all():
            raise CrownError("Ambiguous cervical surface requires a thickness profile")
        # Protect the full band through the highest point of a tilted base.
        # Audit every downward-facing triangle too, including steep chamfers
        # and noisy walls outside the fixed band.
        # Start the transition at the top of the protected band. Clamping
        # just the basal vertices would leave a full step on the next edge.
        # max smoothstep derivative = 3/2. Preserve the linear slope
        # bound 1/min_wall_mm even on the steepest part of the ramp.
        ramp *= 1.5
        height -= height[basal].max()
        potential = height <= _ZERO_DIST_EPS
        height[potential] = 0
        # A rigid rotation can put an axis-parallel wall just below zero.
        potential[mesh.faces[axial < -_PARALLEL_EDGE_EPS]] = True
        collar = mesh.used_vertex_indices[potential[mesh.used_vertex_indices]]
    return smoothstep_s(np.clip(height / ramp, 0, 1))[:, None], collar


def _resolve_mesiodistal_axis(
    axis: np.ndarray,
    mesiodistal_lps: Any,
    original: _MeshQueryAccel,
    neighbours: list[_MeshQueryAccel],
) -> np.ndarray:
    """Return an SO(3)-equivariant unit mesiodistal axis strictly orthogonal to ``axis``."""
    if mesiodistal_lps is not None:
        md_raw = _unit_direction(mesiodistal_lps, "mesiodistal_lps")
        md_perp = md_raw - float(np.dot(md_raw, axis)) * axis
        perp_norm = float(np.linalg.norm(md_perp))
        if not np.isfinite(perp_norm) or perp_norm <= 1e-3:
            raise CrownError("mesiodistal_lps must not be parallel to direction_lps")
        return md_perp / perp_norm

    center = original.used_vertices.mean(axis=0)
    if len(neighbours) == 2:
        diff = neighbours[1].used_vertices.mean(axis=0) - neighbours[0].used_vertices.mean(axis=0)
        diff_perp = diff - float(np.dot(diff, axis)) * axis
        norm = float(np.linalg.norm(diff_perp))
        if np.isfinite(norm) and norm > _MIN_VECTOR_NORM:
            return diff_perp / norm
    if len(neighbours) >= 1:
        for nb in neighbours:
            diff = nb.used_vertices.mean(axis=0) - center
            diff_perp = diff - float(np.dot(diff, axis)) * axis
            norm = float(np.linalg.norm(diff_perp))
            if np.isfinite(norm) and norm > _MIN_VECTOR_NORM:
                return diff_perp / norm

    # Opposing-only or axially stacked fallback: intrinsic transverse principal axis of crown,
    # falling back to singularity-free minimum-component orthogonal basis on S^2.
    rel = original.used_vertices - center
    proj = rel - np.outer(rel @ axis, axis)
    _, sv, vt = np.linalg.svd(proj, full_matrices=False)
    if len(sv) >= 2 and sv[0] > _MIN_VECTOR_NORM and sv[0] > 1.001 * sv[1]:
        cand = vt[0] - float(np.dot(vt[0], axis)) * axis
        cn = float(np.linalg.norm(cand))
        if cn > _MIN_VECTOR_NORM:
            return cand / cn
    ref = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(axis)))]
    ortho = np.cross(axis, ref)
    return ortho / float(np.linalg.norm(ortho))


def resolve_collisions_bsr(crown_mesh, adjacent_meshes, *, opposing_mesh=None,
                           settings: CollisionSettings) -> CollisionResult:
    """R-08 CAD 0x180106b10 on a closed outer envelope, without mutating inputs.

    One update per iteration. Opposing contact overrides the proximal mode.
    The fixed intaglio is sampled before and after the proposed adjustment.
    Failure to converge or to preserve material raises without returning a candidate.
    """
    from .crown_eval import _mesh_query, audit_wall_thickness, margin_seal_gap_mm, audit_cervical_join
    from .crown_bottom import stitch_cervical_band
    from .mesh_ops import _brush_intersection_count

    if not isinstance(settings, CollisionSettings):
        raise CrownError("CollisionSettings required")
    if settings.cervical_join is not None and settings.profile is None:
        raise CrownError("Cervical join requires a thickness profile")
    limit = settings.max_iterations
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise CrownError("max_iterations must be in 1..1000")
    max_move = _validate_finite_float("max_move_mm", settings.max_move_mm, min_value=0)
    max_shrink = _validate_finite_float("max_shrink_fraction", settings.max_shrink_fraction, min_value=0)
    if max_shrink >= 1:
        raise CrownError("max_shrink_fraction must be less than one")
    axis = _unit_direction(settings.direction_lps, "direction_lps")
    original = _mesh_query(crown_mesh, "crown")
    comp_labels = _vertex_components(original.faces, len(original.vertices))
    if len(np.unique(comp_labels[original.faces[:, 0]])) != 1:
        raise CrownError("Crown envelope must be a single connected closed shell")
    neighbours = [_mesh_query(mesh, "adjacent") for mesh in adjacent_meshes]
    opposing = _mesh_query(opposing_mesh, "opposing") if opposing_mesh is not None else None
    if len(neighbours) > 2 or (not neighbours and opposing is None):
        raise CrownError("Expected one or two neighbours and/or an opposing mesh")
    x = _resolve_mesiodistal_axis(axis, settings.mesiodistal_lps, original, neighbours)
    center = original.used_vertices.mean(axis=0)
    # Mode 1 push direction is strictly projected orthogonal to occlusal ``axis`` so
    # adjacent teeth with deep roots never push the crown axially into the antagonist.
    directions = []
    for other in neighbours:
        raw_dir = other.used_vertices.mean(axis=0) - center
        directions.append(raw_dir - float(np.dot(raw_dir, axis)) * axis)
    faces = original.faces
    vertices = original.vertices.copy()
    pose = np.eye(4)
    assert_rigid(pose)
    modes = []
    scale = 1.0
    translations = 0
    max_displacement = 0.0
    margin_motion = 0.0
    lateral = np.outer((vertices - center) @ x, x)
    for iteration in range(limit + 1):
        current = original if not iteration else _MeshQueryAccel(vertices, faces)
        if opposing is not None and _overlaps(current, opposing, (axis, x)):
            mode = 0
        else:
            hits = [j for j, other in enumerate(neighbours) if _overlaps(current, other, (x, axis))]
            mode = len(hits) if hits else None
        if not iteration or mode is None:
            if np.any(np.einsum("ij,ij->i", current.n2, original.n2) <= 0):
                raise CrownError("Collision correction inverted a face")
            wall = audit_wall_thickness(settings.inner_wall_lps, (vertices, faces),
                                        config=settings.config, profile=settings.profile)
            if wall.below_minimum:
                raise CrownError("Insufficient wall thickness")
            if settings.profile is not None:
                seal = margin_seal_gap_mm(settings.profile.margin_lps, (vertices, faces),
                                          config=settings.config, original_vertices_lps=original.vertices)
                margin_motion = seal.max_displacement_mm
                if seal.exceeds_max_gap:
                    raise CrownError("The thickness profile margin exceeds the configured seal gap")
        if mode is None:
            n_self_int = int(_brush_intersection_count(vertices, faces))
            if n_self_int > 0:
                raise CrownError(f"Collision correction induced {n_self_int} self-intersecting triangle pair(s)")
            if _signed_volume_faces(vertices, faces) <= _MIN_COMPONENT_VOLUME:
                raise CrownError("Collision correction collapsed crown enclosed volume")
            local = (vertices - original.vertices) - pose[:3, 3]
            reference = (np.array(settings.profile.margin_lps, float, copy=True)
                         if settings.profile is not None else None)
            audit = None
            minimum = wall.min_sampled_wall_mm
            if settings.cervical_join is not None:
                try:
                    vertices, faces, rim, count = stitch_cervical_band(
                        vertices, faces, settings.cervical_join, settings.profile.occlusal_direction_lps)
                except MeshError as exc:
                    raise CrownError(f"Cervical join: {exc}") from exc
                n_join_si = int(_brush_intersection_count(vertices, faces))
                if n_join_si > 0:
                    raise CrownError(f"Cervical join induced {n_join_si} self-intersecting triangle pair(s)")
                contexts = neighbours + ([] if opposing is None else [opposing])
                audit = audit_cervical_join((vertices, faces), vertices[rim], count, contexts, settings)
                minimum = audit.min_sampled_wall_mm
                margin_motion = max(margin_motion, audit.reference_to_rim_mm, audit.rim_to_reference_mm)
            return CollisionResult(vertices, faces.copy(), tuple(modes), minimum,
                                   rigid_pose_lps=pose, local_deformation_lps=local,
                                   original_margin_lps=reference, join_audit=audit,
                                   translation_mm=translations * 0.005, shrink_fraction=1 - scale,
                                   max_displacement_mm=max_displacement, max_margin_displacement_mm=margin_motion)
        if not iteration:
            weights, collar = _cervical_weights(original, axis, settings)
            if weights is None:
                max_move = min(max_move, settings.config.max_margin_gap_mm)
        if iteration == limit:
            raise CrownError("Collision correction did not converge")
        modes.append(mode)
        if mode == 2:
            # Anisotropic shape edit, separate from the rigid pose.
            scale *= 0.995
            if scale < 1 - max_shrink:
                raise CrownError("Collision correction exceeds shrink limit")
        else:
            translations += 1
            if translations * 0.005 > max_move:
                raise CrownError("Collision correction exceeds translation limit")
            direction = axis if mode == 0 else _unit_direction(directions[hits[0]], "neighbour direction")
            pose[:3, 3] -= 0.005 * direction
            assert_rigid(pose)
        delta = pose[:3, 3] + (scale - 1) * lateral
        if weights is not None:
            delta *= weights
        max_displacement = float(np.linalg.norm(delta, axis=1).max())
        if not np.isfinite(max_displacement) or max_displacement > max_move:
            raise CrownError("Collision correction exceeds displacement limit")
        vertices = original.vertices + delta
        if collar is not None:
            motion = np.linalg.norm(vertices[collar] - original.vertices[collar], axis=1)
            margin_motion = float(motion.max())
            if not np.isfinite(margin_motion) or margin_motion > settings.config.max_margin_gap_mm:
                raise CrownError("Estimated cervical displacement exceeds the seal limit")


def analyze_crown_contacts(
    crown_mesh_path: str | os.PathLike[str] | PurePath,
    opposing_mesh_path: str | os.PathLike[str] | PurePath,
    *,
    mesial_mesh_path: str | os.PathLike[str] | PurePath | None = None,
    distal_mesh_path: str | os.PathLike[str] | PurePath | None = None,
    contact_tolerance_mm: float,
    min_size_mm: float,
    max_size_mm: float,
    spec: VirtualCrownSpec | None = None,
    collision_settings: CollisionSettings | None = None,
) -> CrownAnalysisResult:
    """Load crown/opposing/optional adjacent meshes and analyze static contacts.

    Every provided mesh is loaded strictly via ``ivn.mesh_io.load_mesh``, validated
    via ``ivn.mesh_qc.check_mesh`` and ``ivn.mesh_qc.check_units`` with caller-supplied
    ``min_size_mm`` / ``max_size_mm``, plus closed watertightness and outward normals.
    Missing optional adjacent meshes yield ``None`` contacts (never ``0.0``).
    With collision_settings the returned mesh and contacts describe an ESTIMATED
    proposal. The optional spec describes the original, unadjusted template.
    """
    tol = _validate_finite_float(
        "contact_tolerance_mm",
        contact_tolerance_mm,
        min_value=0.0,
        strict_min=False,
    )
    min_sz = _validate_finite_float("min_size_mm", min_size_mm, min_value=0.0, strict_min=True)
    max_sz = _validate_finite_float("max_size_mm", max_size_mm, min_value=0.0, strict_min=True)
    if not (min_sz < max_sz):
        raise CrownError(f"min_size_mm ({min_sz}) must be strictly less than max_size_mm ({max_sz})")

    if spec is not None:
        _validate_spec(spec)

    qc_reports: dict[str, Any] = {}

    crown_v, crown_f, crown_qc = _load_and_validate_mesh_role(
        crown_mesh_path,
        role="crown",
        min_size_mm=min_sz,
        max_size_mm=max_sz,
    )
    qc_reports["crown"] = crown_qc

    opp_v, opp_f, opp_qc = _load_and_validate_mesh_role(
        opposing_mesh_path,
        role="opposing",
        min_size_mm=min_sz,
        max_size_mm=max_sz,
    )
    qc_reports["opposing"] = opp_qc

    mesial_mesh: tuple[np.ndarray, np.ndarray] | None = None
    if mesial_mesh_path is not None:
        mes_v, mes_f, mes_qc = _load_and_validate_mesh_role(
            mesial_mesh_path,
            role="mesial",
            min_size_mm=min_sz,
            max_size_mm=max_sz,
        )
        qc_reports["mesial"] = mes_qc
        mesial_mesh = (mes_v, mes_f)

    distal_mesh: tuple[np.ndarray, np.ndarray] | None = None
    if distal_mesh_path is not None:
        dist_v, dist_f, dist_qc = _load_and_validate_mesh_role(
            distal_mesh_path,
            role="distal",
            min_size_mm=min_sz,
            max_size_mm=max_sz,
        )
        qc_reports["distal"] = dist_qc
        distal_mesh = (dist_v, dist_f)

    if collision_settings is not None:
        adjusted = resolve_collisions_bsr(
            (crown_v, crown_f), [mesh for mesh in (mesial_mesh, distal_mesh) if mesh is not None],
            opposing_mesh=(opp_v, opp_f), settings=collision_settings,
        )
        crown_v, crown_f = adjusted.vertices_lps, adjusted.faces
        try:
            check_units(crown_v, min_extent_mm=min_sz, max_extent_mm=max_sz)
        except MeshError as exc:
            raise CrownError("Adjusted crown outside configured size limits") from exc
        qc_reports["crown"] = check_mesh(crown_v, crown_f)
        qc_reports["collision"] = dict(status=adjusted.status, modes=adjusted.modes,
                                       min_sampled_wall_mm=adjusted.min_sampled_wall_mm,
                                       rigid_pose_lps=adjusted.rigid_pose_lps.tolist(),
                                       join_audit=vars(adjusted.join_audit) if adjusted.join_audit else None,
                                       translation_mm=adjusted.translation_mm,
                                       shrink_fraction=adjusted.shrink_fraction,
                                       max_displacement_mm=adjusted.max_displacement_mm,
                                       max_margin_displacement_mm=adjusted.max_margin_displacement_mm)
    occlusal_contact = _compute_contact_validated(crown_v, crown_f, opp_v, opp_f, tol)
    mesial_contact = (
        _compute_contact_validated(crown_v, crown_f, mesial_mesh[0], mesial_mesh[1], tol)
        if mesial_mesh is not None
        else None
    )
    distal_contact = (
        _compute_contact_validated(crown_v, crown_f, distal_mesh[0], distal_mesh[1], tol)
        if distal_mesh is not None
        else None
    )

    return CrownAnalysisResult(
        crown_vertices=crown_v,
        crown_faces=crown_f,
        spec=spec,
        occlusal_contact=occlusal_contact,
        mesial_contact=mesial_contact,
        distal_contact=distal_contact,
        qc_reports=qc_reports,
        frame="CBCT_LPS",
    )
