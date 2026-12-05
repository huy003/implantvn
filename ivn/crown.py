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
     face-vertex, edge-edge, and symmetric interior penetration via exact
     generalized winding numbers).
   - Optional contacts not provided (e.g. ``mesial_mesh_path=None`` or
     ``distal_mesh_path=None``) remain ``None``, never ``0.0``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ivn.mesh_io import MeshIOError, load_mesh
from ivn.mesh_qc import MeshError, check_mesh, check_units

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
_MOLLER_EPS = 1e-12
_CONTACT_SUBDIV_MAX_DEPTH = 5
_CONTACT_MAX_ACTIVE_TRIS = 32768
_PAIR_BATCH_TARGET = 200000
_EDGE_PAIR_EXACT_LIMIT = 50000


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


def _validate_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise CrownError(f"{name} must be a real float, not bool ({value!r})")
    if isinstance(value, (str, bytes, dict, list, tuple)):
        raise CrownError(f"{name} must be a scalar float, got {type(value).__name__}")
    if isinstance(value, np.ndarray) and value.ndim != 0:
        raise CrownError(f"{name} must be a scalar float, got ndarray of shape {value.shape}")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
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
    if value is None or isinstance(value, (str, bytes, dict, bool, np.bool_)):
        raise CrownError(f"{name} must be a 3-element finite numeric vector, got {value!r}")
    if isinstance(value, (list, tuple)):
        if len(value) != 3:
            raise CrownError(f"{name} must have length 3, got {len(value)}")
        for item in value:
            if isinstance(item, (bool, np.bool_)):
                raise CrownError(f"{name} must not contain bool elements: {value!r}")
    raw = np.asarray(value)
    if raw.dtype == bool or raw.ndim != 1 or raw.shape[0] != 3:
        raise CrownError(f"{name} must have shape (3,) and numeric dtype, got shape={raw.shape}, dtype={raw.dtype}")
    if raw.dtype == object:
        for item in raw.tolist():
            if isinstance(item, (bool, np.bool_)):
                raise CrownError(f"{name} must not contain bool elements: {value!r}")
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

    if isinstance(spec.site_fdi, (bool, np.bool_)) or not isinstance(spec.site_fdi, (int, np.integer)):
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
        b_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(a_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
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

    # Verify every face-connected shell has strictly positive enclosed volume (outward normals).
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
        w_bc = np.where(denom_bc[mask_bc] > 0.0, d4_m_d3[mask_bc] / np.where(denom_bc[mask_bc] > 0.0, denom_bc[mask_bc], 1.0), 0.0)
        out[mask_bc] = b[mask_bc] + w_bc[:, None] * (c[mask_bc] - b[mask_bc])

    # Region AC (edge AC)
    denom_ac = d2 - d6
    mask_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(mask_ac):
        w_ac = np.where(denom_ac[mask_ac] > 0.0, d2[mask_ac] / np.where(denom_ac[mask_ac] > 0.0, denom_ac[mask_ac], 1.0), 0.0)
        out[mask_ac] = a[mask_ac] + w_ac[:, None] * ac[mask_ac]

    # Region C (vertex C)
    mask_c = (d6 >= 0.0) & (d5 <= d6)
    if np.any(mask_c):
        out[mask_c] = c[mask_c]

    # Region AB (edge AB)
    denom_ab = d1 - d3
    mask_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(mask_ab):
        v_ab = np.where(denom_ab[mask_ab] > 0.0, d1[mask_ab] / np.where(denom_ab[mask_ab] > 0.0, denom_ab[mask_ab], 1.0), 0.0)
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
        self.areas = 0.5 * np.linalg.norm(self.n2, axis=1)
        self.used_vertex_indices = np.unique(faces)
        self.used_vertices = vertices[self.used_vertex_indices]
        self.edges = _extract_unique_edges(faces, len(vertices))
        self.edge_p = vertices[self.edges[:, 0]]
        self.edge_q = vertices[self.edges[:, 1]]
        self.edge_min = np.minimum(self.edge_p, self.edge_q)
        self.edge_max = np.maximum(self.edge_p, self.edge_q)

        # Sample cloud of guaranteed on-surface points for tight exact distance upper bounds.
        self._ub_points = np.vstack((self.used_vertices, self.centroids))
        self._ub_tree = cKDTree(self._ub_points)

    def closest_points(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return exact ``(distances, closest_points)`` from ``points (K, 3)`` to mesh surface."""
        pts = np.asarray(points, dtype=np.float64)
        n_pts = len(pts)
        if n_pts == 0:
            return np.empty((0,), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

        n_tris = len(self.faces)
        ub_dist, ub_idx = self._ub_tree.query(pts, k=1)
        ub_dist = np.asarray(ub_dist, dtype=np.float64)
        best_d2 = ub_dist * ub_dist
        best_pts = self._ub_points[np.asarray(ub_idx, dtype=np.int64)].copy()

        chunk_size = max(1, _PAIR_BATCH_TARGET // max(n_tris, 1))
        for start in range(0, n_pts, chunk_size):
            end = min(n_pts, start + chunk_size)
            p_chunk = pts[start:end]
            ub2_chunk = best_d2[start:end]

            # Exact AABB lower bound: dist(p, AABB(tri))^2 <= dist(p, tri)^2.
            dx = np.maximum(0.0, np.maximum(self.tri_min[None, :, 0] - p_chunk[:, None, 0], p_chunk[:, None, 0] - self.tri_max[None, :, 0]))
            dy = np.maximum(0.0, np.maximum(self.tri_min[None, :, 1] - p_chunk[:, None, 1], p_chunk[:, None, 1] - self.tri_max[None, :, 1]))
            dz = np.maximum(0.0, np.maximum(self.tri_min[None, :, 2] - p_chunk[:, None, 2], p_chunk[:, None, 2] - self.tri_max[None, :, 2]))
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
            d2_best = pair_d2[best_order]
            p_best = proj[best_order]

            global_q = start + q_best
            improved = d2_best < best_d2[global_q]
            if np.any(improved):
                best_d2[global_q[improved]] = d2_best[improved]
                best_pts[global_q[improved]] = p_best[improved]

        return np.sqrt(np.maximum(best_d2, 0.0)), best_pts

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

    def signed_distances(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(signed_dist, closest_pts, strictly_inside)`` for ``points (K, 3)``."""
        dist, closest = self.closest_points(points)
        inside = np.zeros(len(points), dtype=bool)
        if len(points) == 0:
            return dist, closest, inside

        in_box = np.all((points > self.bbox_min) & (points < self.bbox_max), axis=1)
        check_mask = in_box & (dist > _SURFACE_EPS)
        if np.any(check_mask):
            wn = self.winding_numbers(points[check_mask])
            inside[check_mask] = wn > 0.5

        sd = np.where(inside, -dist, np.where(dist <= _ZERO_DIST_EPS, 0.0, dist))
        return sd, closest, inside


def _min_edge_to_edge(
    accel_a: _MeshQueryAccel,
    accel_b: _MeshQueryAccel,
    upper_bound_d2: float,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Exact minimum edge-to-edge squared distance using AABB pruning against ``upper_bound_d2``."""
    best_d2 = float(upper_bound_d2)
    best_pa: np.ndarray | None = None
    best_pb: np.ndarray | None = None

    n_a = len(accel_a.edges)
    n_b = len(accel_b.edges)
    if n_a == 0 or n_b == 0 or best_d2 <= 0.0:
        return best_d2, best_pa, best_pb

    chunk_size = max(1, _PAIR_BATCH_TARGET // max(n_b, 1))
    for start in range(0, n_a, chunk_size):
        end = min(n_a, start + chunk_size)
        a_min = accel_a.edge_min[start:end]
        a_max = accel_a.edge_max[start:end]

        dx = np.maximum(0.0, np.maximum(a_min[:, None, 0] - accel_b.edge_max[None, :, 0], accel_b.edge_min[None, :, 0] - a_max[:, None, 0]))
        dy = np.maximum(0.0, np.maximum(a_min[:, None, 1] - accel_b.edge_max[None, :, 1], accel_b.edge_min[None, :, 1] - a_max[:, None, 1]))
        dz = np.maximum(0.0, np.maximum(a_min[:, None, 2] - accel_b.edge_max[None, :, 2], accel_b.edge_min[None, :, 2] - a_max[:, None, 2]))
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


def _clip_segments_to_aabb(
    p0: np.ndarray,
    p1: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Liang-Barsky slab clip of segments ``[p0, p1]`` to ``[box_min, box_max]``.

    Returns ``(hit_mask, t_lo, t_hi)`` with ``0 <= t_lo <= t_hi <= 1`` for hit segments.
    """
    n = len(p0)
    t_lo = np.zeros(n, dtype=np.float64)
    t_hi = np.ones(n, dtype=np.float64)
    hit = np.ones(n, dtype=bool)
    d = p1 - p0

    for axis in range(3):
        da = d[:, axis]
        pa = p0[:, axis]
        bmin = float(box_min[axis])
        bmax = float(box_max[axis])

        parallel = np.abs(da) <= 1e-15
        hit &= ~(parallel & ((pa < bmin) | (pa > bmax)))

        non_par = ~parallel
        if np.any(non_par):
            inv_d = 1.0 / da[non_par]
            t1 = (bmin - pa[non_par]) * inv_d
            t2 = (bmax - pa[non_par]) * inv_d
            t_enter = np.minimum(t1, t2)
            t_exit = np.maximum(t1, t2)
            t_lo[non_par] = np.maximum(t_lo[non_par], t_enter)
            t_hi[non_par] = np.minimum(t_hi[non_par], t_exit)

    hit &= t_lo <= t_hi
    return hit, t_lo, t_hi


def _segment_triangle_hit_midpoints(
    seg_p0: np.ndarray,
    seg_p1: np.ndarray,
    seg_min: np.ndarray,
    seg_max: np.ndarray,
    t_lo: np.ndarray,
    t_hi: np.ndarray,
    dst: _MeshQueryAccel,
) -> np.ndarray:
    """Compute segment midpoints between Möller-Trumbore crossings with ``dst`` triangles.

    Guarantees sampling strictly inside arbitrarily thin penetrating slabs where
    uniform sampling along clipped edges could step over the overlap.
    """
    n_seg = len(seg_p0)
    n_tri = len(dst.faces)
    if n_seg == 0 or n_tri == 0:
        return np.empty((0, 3), dtype=np.float64)

    seg_d = seg_p1 - seg_p0
    e1 = dst.v1 - dst.v0
    e2 = dst.v2 - dst.v0

    hits_by_seg: dict[int, list[float]] = {}
    chunk_size = max(1, _PAIR_BATCH_TARGET // max(n_tri, 1))
    pad = 1e-11

    for start in range(0, n_seg, chunk_size):
        end = min(n_seg, start + chunk_size)
        smin = seg_min[start:end]
        smax = seg_max[start:end]

        ov = (
            (smin[:, None, 0] <= dst.tri_max[None, :, 0] + pad)
            & (smax[:, None, 0] >= dst.tri_min[None, :, 0] - pad)
            & (smin[:, None, 1] <= dst.tri_max[None, :, 1] + pad)
            & (smax[:, None, 1] >= dst.tri_min[None, :, 1] - pad)
            & (smin[:, None, 2] <= dst.tri_max[None, :, 2] + pad)
            & (smax[:, None, 2] >= dst.tri_min[None, :, 2] - pad)
        )
        si, ti = np.nonzero(ov)
        if len(si) == 0:
            continue

        gsi = start + si
        d_vec = seg_d[gsi]
        p_vec = np.cross(d_vec, e2[ti])
        det = np.einsum("ij,ij->i", e1[ti], p_vec)
        non_par = np.abs(det) > _MOLLER_EPS
        if not np.any(non_par):
            continue

        gsi = gsi[non_par]
        ti = ti[non_par]
        d_vec = d_vec[non_par]
        p_vec = p_vec[non_par]
        inv_det = 1.0 / det[non_par]

        t_vec = seg_p0[gsi] - dst.v0[ti]
        u = np.einsum("ij,ij->i", t_vec, p_vec) * inv_det
        valid_u = (u >= -1e-9) & (u <= 1.0 + 1e-9)
        if not np.any(valid_u):
            continue

        gsi = gsi[valid_u]
        ti = ti[valid_u]
        d_vec = d_vec[valid_u]
        t_vec = t_vec[valid_u]
        inv_det = inv_det[valid_u]
        u = u[valid_u]

        q_vec = np.cross(t_vec, e1[ti])
        v = np.einsum("ij,ij->i", d_vec, q_vec) * inv_det
        valid_v = (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
        if not np.any(valid_v):
            continue

        gsi = gsi[valid_v]
        ti = ti[valid_v]
        q_vec = q_vec[valid_v]
        inv_det = inv_det[valid_v]

        t_hit = np.einsum("ij,ij->i", e2[ti], q_vec) * inv_det
        valid_t = (t_hit >= -1e-9) & (t_hit <= 1.0 + 1e-9)
        if not np.any(valid_t):
            continue

        for s_idx, th in zip(gsi[valid_t].tolist(), t_hit[valid_t].tolist()):
            hits_by_seg.setdefault(s_idx, []).append(min(1.0, max(0.0, th)))

    if not hits_by_seg:
        return np.empty((0, 3), dtype=np.float64)

    pts_out: list[np.ndarray] = []
    for s_idx, ts in hits_by_seg.items():
        all_t = sorted(set([float(t_lo[s_idx]), float(t_hi[s_idx])] + ts))
        mids = [0.5 * (all_t[k] + all_t[k + 1]) for k in range(len(all_t) - 1) if all_t[k + 1] - all_t[k] > 1e-12]
        if mids:
            t_arr = np.asarray(mids, dtype=np.float64)[:, None]
            pts_out.append(seg_p0[s_idx][None, :] + t_arr * seg_d[s_idx][None, :])

    if not pts_out:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(pts_out)


def _collect_penetration_candidates(
    src: _MeshQueryAccel,
    dst: _MeshQueryAccel,
    ov_min: np.ndarray,
    ov_max: np.ndarray,
    extra_edge_points: np.ndarray | None,
) -> np.ndarray:
    """Collect candidate points on ``src`` inside the overlap AABB ``[ov_min, ov_max]``."""
    pad = 1e-9
    bmin = ov_min - pad
    bmax = ov_max + pad
    parts: list[np.ndarray] = []

    # 1. All vertices of src inside overlap AABB (exact for vertex penetration).
    v_in = np.all((src.used_vertices >= bmin) & (src.used_vertices <= bmax), axis=1)
    if np.any(v_in):
        parts.append(src.used_vertices[v_in])

    # 2. Clipped edges of src inside overlap AABB + segment-triangle crossing midpoints.
    e_ov = np.all((src.edge_min <= bmax) & (src.edge_max >= bmin), axis=1)
    if np.any(e_ov):
        ep0 = src.edge_p[e_ov]
        ep1 = src.edge_q[e_ov]
        hit, t_lo, t_hi = _clip_segments_to_aabb(ep0, ep1, bmin, bmax)
        if np.any(hit):
            hp0 = ep0[hit]
            hp1 = ep1[hit]
            hlo = t_lo[hit]
            hhi = t_hi[hit]
            hd = hp1 - hp0
            # Sample 5 points along each clipped edge interval (including midpoint).
            fracs = np.linspace(0.0, 1.0, 5, dtype=np.float64)
            t_samples = hlo[:, None] + (hhi - hlo)[:, None] * fracs[None, :]
            edge_pts = (hp0[:, None, :] + t_samples[:, :, None] * hd[:, None, :]).reshape(-1, 3)
            parts.append(edge_pts)

            # Exact Möller-Trumbore crossing midpoints for arbitrarily thin penetrating features.
            clip_p0 = hp0 + hlo[:, None] * hd
            clip_p1 = hp0 + hhi[:, None] * hd
            clip_min = np.minimum(clip_p0, clip_p1)
            clip_max = np.maximum(clip_p0, clip_p1)
            cross_pts = _segment_triangle_hit_midpoints(hp0, hp1, clip_min, clip_max, hlo, hhi, dst)
            if len(cross_pts) > 0:
                parts.append(cross_pts)

    # 3. Centroids of src triangles overlapping [ov_min, ov_max].
    t_ov = np.all((src.tri_min <= bmax) & (src.tri_max >= bmin), axis=1)
    if np.any(t_ov):
        cands_c = src.centroids[t_ov]
        c_in = np.all((cands_c >= bmin) & (cands_c <= bmax), axis=1)
        if np.any(c_in):
            parts.append(cands_c[c_in])

    # 4. Exact edge-edge witness points (catches skew crossed penetrating ridges exactly).
    if extra_edge_points is not None and len(extra_edge_points) > 0:
        ex_in = np.all((extra_edge_points >= bmin) & (extra_edge_points <= bmax), axis=1)
        if np.any(ex_in):
            parts.append(extra_edge_points[ex_in])

    # 5. Projections of a 3x3x3 overlap-box lattice onto src (catches giant face-interior slicing).
    grid_1d = [np.linspace(float(ov_min[k]), float(ov_max[k]), 3, dtype=np.float64) for k in range(3)]
    gx, gy, gz = np.meshgrid(grid_1d[0], grid_1d[1], grid_1d[2], indexing="ij")
    lattice = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    _, proj_src = src.closest_points(lattice)
    p_in = np.all((proj_src >= bmin) & (proj_src <= bmax), axis=1)
    if np.any(p_in):
        parts.append(proj_src[p_in])

    if not parts:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(parts)


def _overlap_edge_witness_points(
    accel_a: _MeshQueryAccel,
    accel_b: _MeshQueryAccel,
    ov_min: np.ndarray,
    ov_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute closest point pairs for edges of A and B intersecting the overlap AABB."""
    pad = 1e-9
    bmin = ov_min - pad
    bmax = ov_max + pad
    ea_idx = np.nonzero(np.all((accel_a.edge_min <= bmax) & (accel_a.edge_max >= bmin), axis=1))[0]
    eb_idx = np.nonzero(np.all((accel_b.edge_min <= bmax) & (accel_b.edge_max >= bmin), axis=1))[0]
    if len(ea_idx) == 0 or len(eb_idx) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    n_pairs = len(ea_idx) * len(eb_idx)
    if n_pairs > _EDGE_PAIR_EXACT_LIMIT:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    ga = np.repeat(ea_idx, len(eb_idx))
    gb = np.tile(eb_idx, len(ea_idx))
    c1, c2, _ = _closest_points_segments_pairs(
        accel_a.edge_p[ga],
        accel_a.edge_q[ga],
        accel_b.edge_p[gb],
        accel_b.edge_q[gb],
    )
    return c1, c2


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

    Uses exact 1-Lipschitz centroid-radius bounds for definite accept/reject,
    conservative AABB pruning, adaptive 1-to-4 subdivision of uncertain boundary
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

    # Active triangles as (K, 3, 3) vertex coordinates.
    active = np.stack((crown.v0[init_mask], crown.v1[init_mask], crown.v2[init_mask]), axis=1)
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

        sd_c, _, _ = other.signed_distances(centroids)

        # Signed distance is globally 1-Lipschitz: |s(x) - s(c)| <= ||x - c|| <= radius.
        def_accept = (sd_c + radii) <= tol_eff
        def_reject = (sd_c - radii) > tol_eff

        if np.any(def_accept):
            area_acc += float(np.sum(areas[def_accept]))

        uncertain = ~(def_accept | def_reject)
        active = active[uncertain]
        if len(active) == 0:
            break

        if depth < _CONTACT_SUBDIV_MAX_DEPTH and len(active) * 4 <= _CONTACT_MAX_ACTIVE_TRIS:
            a0 = active[:, 0, :]
            a1 = active[:, 1, :]
            a2 = active[:, 2, :]
            m01 = 0.5 * (a0 + a1)
            m12 = 0.5 * (a1 + a2)
            m20 = 0.5 * (a2 + a0)

            t0 = np.stack((a0, m01, m20), axis=1)
            t1 = np.stack((m01, a1, m12), axis=1)
            t2 = np.stack((m20, m12, a2), axis=1)
            t3 = np.stack((m01, m12, m20), axis=1)
            active = np.concatenate((t0, t1, t2, t3), axis=0)
        else:
            break

    # Evaluate remaining leaf boundary triangles via exact linear level-set clipping.
    if len(active) > 0:
        v0 = active[:, 0, :]
        v1 = active[:, 1, :]
        v2 = active[:, 2, :]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

        all_verts = active.reshape(-1, 3)
        # Deduplicate shared sub-triangle vertices before querying signed distance.
        clean_verts = all_verts.copy()
        clean_verts[clean_verts == 0.0] = 0.0
        uniq_verts, inv = np.unique(clean_verts, axis=0, return_inverse=True)
        uniq_sd, _, _ = other.signed_distances(uniq_verts)
        tri_sd = uniq_sd[inv].reshape(-1, 3)

        fracs = _marching_triangles_contact_fraction(tri_sd[:, 0], tri_sd[:, 1], tri_sd[:, 2], tol_eff)
        area_acc += float(np.sum(areas * fracs))

    return float(min(max(area_acc, 0.0), total_crown_area))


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

    # 1. Exact two-sided unsigned surface-to-surface distance:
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

    # 2. Exact two-sided penetration check (only needed if AABBs strictly overlap).
    ov_min = np.maximum(accel_a.bbox_min, accel_b.bbox_min)
    ov_max = np.minimum(accel_a.bbox_max, accel_b.bbox_max)
    aabbs_overlap = bool(np.all(ov_min < ov_max))

    max_pen = 0.0
    pen_crown_pt: np.ndarray | None = None
    pen_other_pt: np.ndarray | None = None

    if aabbs_overlap:
        ex_a, ex_b = _overlap_edge_witness_points(accel_a, accel_b, ov_min, ov_max)

        # Side 1: crown surface points strictly inside other solid.
        cands_a = _collect_penetration_candidates(accel_a, accel_b, ov_min, ov_max, ex_a)
        if len(cands_a) > 0:
            sd_a, closest_on_b, inside_b = accel_b.signed_distances(cands_a)
            if np.any(inside_b):
                in_idx = np.nonzero(inside_b)[0]
                depths = -sd_a[in_idx]
                k = int(np.argmax(depths))
                depth_a = float(depths[k])
                if depth_a > max_pen:
                    max_pen = depth_a
                    pen_crown_pt = cands_a[in_idx[k]].copy()
                    pen_other_pt = closest_on_b[in_idx[k]].copy()

        # Side 2: other surface points strictly inside crown solid.
        cands_b = _collect_penetration_candidates(accel_b, accel_a, ov_min, ov_max, ex_b)
        if len(cands_b) > 0:
            sd_b, closest_on_a, inside_a = accel_a.signed_distances(cands_b)
            if np.any(inside_a):
                in_idx = np.nonzero(inside_a)[0]
                depths = -sd_b[in_idx]
                k = int(np.argmax(depths))
                depth_b = float(depths[k])
                if depth_b > max_pen:
                    max_pen = depth_b
                    pen_crown_pt = closest_on_a[in_idx[k]].copy()
                    pen_other_pt = cands_b[in_idx[k]].copy()

    if max_pen > _SURFACE_EPS and pen_crown_pt is not None and pen_other_pt is not None:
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


def generate_virtual_crown(spec: VirtualCrownSpec) -> tuple[np.ndarray, np.ndarray]:
    """Generate a closed, watertight virtual crown mesh in ``CBCT_LPS`` (mm).

    Validates ``spec`` fail-closed (raising ``CrownError`` on any invalid field)
    and returns ``(vertices, faces)`` with ``vertices`` float64 ``(N, 3)`` and
    ``faces`` int64 ``(M, 3)``, closed watertight 2-manifold with outward normals
    (``V - E + F == 2``, positive signed volume), passing ``ivn.mesh_qc.check_mesh``,
    centered at ``spec.center_lps`` with exact extents ``(spec.buccolingual_mm,
    spec.mesiodistal_mm, spec.height_mm)`` along the local right-handed
    orthonormal frame ``(b_hat, m_hat, a_hat)``.
    """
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
                w = w_occ + t * (half_h - w_occ)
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
    rot = np.column_stack((b_hat, m_hat, a_hat))
    local_arr = np.asarray(local_verts, dtype=np.float64)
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
) -> CrownAnalysisResult:
    """Load crown/opposing/optional adjacent meshes and analyze static contacts.

    Every provided mesh is loaded strictly via ``ivn.mesh_io.load_mesh``, validated
    via ``ivn.mesh_qc.check_mesh`` and ``ivn.mesh_qc.check_units`` with caller-supplied
    ``min_size_mm`` / ``max_size_mm``, plus closed watertightness and outward normals.
    Missing optional adjacent meshes yield ``None`` contacts (never ``0.0``).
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
