"""F08 — Virtual crown placement and static occlusal/proximal contact contracts.

CURRENT STATUS: STUB ONLY for WP A5-03 (contract architect role).
Implementation belongs to WP A5-03b after Lead review of this contract and
``tests/contracts/test_wp08_crown.py``.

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
   transform verified via ``ivn.frames.assert_rigid`` must leave
   ``min_signed_distance_mm``, ``max_penetration_mm``, and ``penetrating``
   invariant, and transform closest points equivariantly.
4. **No default clinical thresholds (``THAM_SO_MO``):** ``contact_tolerance_mm``,
   ``min_size_mm``, and ``max_size_mm`` are mandatory caller-supplied parameters
   with no hardcoded clinical defaults in code.
5. **Mesh I/O, QC, and Fail-Closed Policy:**
   - Mesh files must be loaded strictly via ``ivn.mesh_io.load_mesh`` and
     validated via ``ivn.mesh_qc.check_mesh`` and ``ivn.mesh_qc.check_units``
     (with caller-supplied ``min_size_mm``, ``max_size_mm``).
   - Corrupt, empty, missing, non-finite (NaN/Inf), degenerate, non-manifold,
     non-watertight (boundary edges / open holes), or wrong-unit meshes MUST
     raise ``CrownError``.
   - Optional contacts not provided (e.g. ``mesial_mesh_path=None`` or
     ``distal_mesh_path=None``) MUST remain ``None``, never ``0.0``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

import numpy as np


class CrownError(Exception):
    """Raised fail-closed when crown specification, mesh loading/QC, or contact analysis fails."""


@dataclass(frozen=True)
class VirtualCrownSpec:
    """Parametric specification for a virtual prosthetic crown in ``CBCT_LPS`` (mm).

    Attributes:
        site_fdi: Permanent FDI tooth number (``11..18, 21..28, 31..38, 41..48``).
        center_lps: Geometric crown center ``(x, y, z)`` in ``CBCT_LPS`` (mm).
        axis_lps: Unit prosthetic axis ``(dx, dy, dz)`` in ``CBCT_LPS`` pointing
            from platform toward apex (per ImplantVN planner convention, e.g.
            ``(0, 0, -1)`` for mandibular site R46; occlusal direction is ``-axis_lps``).
        buccolingual_mm: Crown buccolingual extent (mm, strictly ``> 0``).
        mesiodistal_mm: Crown mesiodistal extent (mm, strictly ``> 0``).
        height_mm: Crown occlusocervical height (mm, strictly ``> 0``).
        frame: Coordinate frame identifier — must be ``"CBCT_LPS"``.
    """

    site_fdi: int
    center_lps: tuple[float, float, float]
    axis_lps: tuple[float, float, float]
    buccolingual_mm: float
    mesiodistal_mm: float
    height_mm: float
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


def generate_virtual_crown(spec: VirtualCrownSpec) -> tuple[np.ndarray, np.ndarray]:
    """Generate a closed, watertight virtual crown mesh in ``CBCT_LPS`` (mm).

    Contract for WP A5-03b:
    - Validate ``spec`` (fail closed with ``CrownError`` on invalid ``site_fdi``,
      ``frame != "CBCT_LPS"``, non-finite/wrong-shape ``center_lps``, non-finite or
      non-unit ``axis_lps``, or bool/non-finite/non-positive dimensions).
    - Return ``(vertices, faces)`` with ``vertices`` float64 ``(N, 3)`` and
      ``faces`` int64 ``(M, 3)``, closed watertight 2-manifold with outward normals,
      passing ``ivn.mesh_qc.check_mesh``.
    """
    raise NotImplementedError("WP A5-03b (ivn/crown.py) not implemented yet")


def signed_distance_mesh_to_mesh(
    crown_vertices: np.ndarray,
    crown_faces: np.ndarray,
    other_vertices: np.ndarray,
    other_faces: np.ndarray,
    *,
    contact_tolerance_mm: float,
) -> ContactResult:
    """Compute signed distance between two closed watertight triangle meshes in ``CBCT_LPS`` (mm).

    Contract for WP A5-03b:
    - ``contact_tolerance_mm`` is a mandatory keyword-only parameter (no default,
      ``THAM_SO_MO``). Must be finite, non-bool, and ``>= 0.0``, else raise ``CrownError``.
    - Both meshes must be non-empty, finite, pass ``ivn.mesh_qc.check_mesh``, and be
      closed watertight 2-manifold surfaces (no boundary edges) with outward normals;
      otherwise raise ``CrownError`` (fail closed).
    - Positive ``min_signed_distance_mm`` indicates clearance (``penetrating=False``,
      ``max_penetration_mm=0.0``); negative indicates interpenetration
      (``penetrating=True``, ``max_penetration_mm=-min_signed_distance_mm``).
    """
    raise NotImplementedError("WP A5-03b (ivn/crown.py) not implemented yet")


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

    Contract for WP A5-03b:
    - Load every provided mesh strictly via ``ivn.mesh_io.load_mesh`` (wrapping
      ``MeshIOError`` in ``CrownError``).
    - Validate every mesh via ``ivn.mesh_qc.check_mesh`` (must have ``ok is True``)
      and ``ivn.mesh_qc.check_units(..., min_extent_mm=min_size_mm, max_extent_mm=max_size_mm)``,
      plus closed watertightness (wrapping ``MeshError`` / failures in ``CrownError``).
    - ``contact_tolerance_mm``, ``min_size_mm``, and ``max_size_mm`` are mandatory
      keyword-only parameters (no defaults, ``THAM_SO_MO``).
    - Return ``mesial_contact=None`` when ``mesial_mesh_path is None`` and
      ``distal_contact=None`` when ``distal_mesh_path is None`` (never ``0.0``).
    """
    raise NotImplementedError("WP A5-03b (ivn/crown.py) not implemented yet")
