"""Clinician-drawn graft region: closed 3D mesh to ROI-cropped voxel occupancy.

Converts a closed, watertight, consistently outward-oriented 2-manifold triangle mesh
in ``CBCT_LPS`` (mm) into a memory-safe :class:`ivn.geom.geometry.CroppedOccupancy` on
a :class:`ivn.geom.dicom_io.Volume` grid, and delegates planned augmentation volume
computation strictly to :func:`ivn.geom.geometry.planned_augmentation`.

Design principles:
- Pure Python + NumPy + SciPy (Python 3.9+ and NumPy 1.26+ compatible; Windows & macOS).
- Zero hardcoded clinical or unit-range defaults: ``min_size_mm`` and ``max_size_mm``
  are mandatory keyword-only parameters.
- Fail closed on every invalid input (open, non-manifold, degenerate, inverted,
  inconsistent winding, wrong units, out-of-FOV, bare ndarray without affine,
  mismatched affine, or bad parameters) via :class:`GraftRegionError`.
- Exact vectorized ``+z`` ray-casting with canonical coordinate-ordered Simulation of
  Simplicity (SoS) tie-breaking and chunked 2D grid spatial indexing keeps peak memory
  well below 100 MiB even on 600^3 CBCT volumes.
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from enum import Enum
from numbers import Real
from pathlib import PurePath
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ivn.bone_audit import SocketAudit, SocketAuditConfig, audit_extraction_socket
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import (
    CroppedMask,
    CroppedOccupancy,
    planned_augmentation,
    rasterize_occupancy,
)
from ivn.geom.grid import GeometryError, LabelMap, assert_affine_matches, validate_voxel_affine
from ivn.mesh_io import MeshIOError, load_mesh
from ivn.mesh_qc import MeshError, check_mesh, check_units
from ivn.phi_f06_guard import (
    DICOM_FORBIDDEN_IDENTIFIER_TAGS as _GUARD_DICOM_TAGS,
    PhiF06GuardError as _PhiF06GuardError,
    validate_clean_identifier as _guard_validate_clean_identifier,
)

_MAX_PAIRS_PER_CHUNK: int = 250_000
_MAX_GRID_ENTRIES: int = 1_000_000
_MAX_GRID_DIM: int = 64
_SURFACE_TOL_MM: float = 1e-9


def _build_xy_grid(
    t_xmin: np.ndarray,
    t_xmax: np.ndarray,
    t_ymin: np.ndarray,
    t_ymax: np.ndarray,
    mx0: float,
    mx1: float,
    my0: float,
    my1: float,
    pad: float = 0.0,
) -> tuple[int, int, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Build a bounded-memory 2D XY uniform grid CSR index for triangle AABBs."""
    n_tri = len(t_xmin)
    rx = mx1 - mx0
    ry = my1 - my0
    ratio = max(1e-3, min(1e3, rx / ry))
    nx = max(1, min(_MAX_GRID_DIM, int(round(math.sqrt(n_tri * ratio)))))
    ny = max(1, min(_MAX_GRID_DIM, int(round(math.sqrt(n_tri / ratio)))))
    eps_x = 1e-9 * rx + pad
    eps_y = 1e-9 * ry + pad

    while True:
        inv_dx = nx / rx
        inv_dy = ny / ry
        cx0 = np.clip(np.floor((t_xmin - eps_x - mx0) * inv_dx).astype(np.int64), 0, nx - 1)
        cx1 = np.clip(np.floor((t_xmax + eps_x - mx0) * inv_dx).astype(np.int64), 0, nx - 1)
        cy0 = np.clip(np.floor((t_ymin - eps_y - my0) * inv_dy).astype(np.int64), 0, ny - 1)
        cy1 = np.clip(np.floor((t_ymax + eps_y - my0) * inv_dy).astype(np.int64), 0, ny - 1)
        span_x = cx1 - cx0 + 1
        span_y = cy1 - cy0 + 1
        n_per_tri = span_x * span_y
        total_entries = int(n_per_tri.sum())
        if total_entries <= _MAX_GRID_ENTRIES or (nx == 1 and ny == 1):
            break
        nx = max(1, nx // 2)
        ny = max(1, ny // 2)

    t_rep = np.repeat(np.arange(n_tri, dtype=np.int64), n_per_tri)
    cum = np.cumsum(n_per_tri)
    local = np.arange(total_entries, dtype=np.int64) - np.repeat(cum - n_per_tri, n_per_tri)
    sx_rep = np.repeat(span_x, n_per_tri)
    dy_off = local // sx_rep
    dx_off = local - dy_off * sx_rep
    c_ids = (np.repeat(cy0, n_per_tri) + dy_off) * nx + (np.repeat(cx0, n_per_tri) + dx_off)

    order = np.argsort(c_ids)
    cell_tris = np.ascontiguousarray(t_rep[order], dtype=np.int64)
    cell_counts = np.bincount(c_ids, minlength=nx * ny).astype(np.int64)
    cell_offsets = np.empty(nx * ny + 1, dtype=np.int64)
    cell_offsets[0] = 0
    np.cumsum(cell_counts, out=cell_offsets[1:])
    return nx, ny, inv_dx, inv_dy, cell_offsets, cell_counts, cell_tris


def _segment_dist_sq(
    pts: np.ndarray,
    a_pts: np.ndarray,
    e_vec: np.ndarray,
    e_len2: np.ndarray,
) -> np.ndarray:
    """Vectorized squared Euclidean distance from points ``pts`` to segments ``[a, a + e]``."""
    pa = pts - a_pts
    t = np.clip(np.einsum("ij,ij->i", pa, e_vec) / e_len2, 0.0, 1.0)
    diff = pa - t[:, None] * e_vec
    return np.einsum("ij,ij->i", diff, diff)


class GraftRegionError(Exception):
    """Raised when a clinician-drawn graft mesh or voxel input fails fail-closed validation."""


def _validate_supersample(supersample: Any) -> int:
    if isinstance(supersample, (bool, np.bool_)) or not isinstance(
        supersample, (int, np.integer)
    ):
        raise GraftRegionError(
            f"supersample must be a positive integer >= 1, got {supersample!r}"
        )
    ss = int(supersample)
    if ss < 1:
        raise GraftRegionError(f"supersample must be >= 1, got {ss}")
    return ss


def _validate_size_bounds(min_size_mm: Any, max_size_mm: Any) -> tuple[float, float]:
    vals: list[float] = []
    for name, raw in (("min_size_mm", min_size_mm), ("max_size_mm", max_size_mm)):
        if isinstance(raw, (bool, np.bool_)) or not isinstance(
            raw, (int, float, np.integer, np.floating)
        ):
            raise GraftRegionError(f"{name} must be a finite float > 0, got {raw!r}")
        val = float(raw)
        if not math.isfinite(val):
            raise GraftRegionError(f"{name} must be finite, got {raw!r}")
        vals.append(val)
    lo, hi = vals[0], vals[1]
    if not (0.0 < lo < hi):
        raise GraftRegionError(
            f"Invalid graft size bounds: require 0 < min_size_mm < max_size_mm, got [{lo}, {hi}]"
        )
    return lo, hi


def _validate_volume(vol: Any) -> Volume:
    if not isinstance(vol, Volume):
        raise GraftRegionError(f"vol must be a Volume instance, got {type(vol).__name__}")
    if not isinstance(vol.data, np.ndarray) or vol.data.ndim != 3:
        raise GraftRegionError("vol.data must be a 3D numpy.ndarray [k, j, i]")
    if any(int(dim) <= 0 for dim in vol.data.shape):
        raise GraftRegionError(f"vol.data dimensions must all be > 0, got {vol.data.shape}")
    try:
        validate_voxel_affine(vol.affine, name="volume.affine")
    except GeometryError as exc:
        raise GraftRegionError(f"Invalid Volume affine: {exc}") from exc
    if not isinstance(vol.spacing, (tuple, list)) or len(vol.spacing) != 3:
        raise GraftRegionError(f"vol.spacing must be a 3-tuple of positive mm, got {vol.spacing!r}")
    for s in vol.spacing:
        if isinstance(s, (bool, np.bool_)) or not isinstance(
            s, (int, float, np.integer, np.floating)
        ):
            raise GraftRegionError(f"vol.spacing contains invalid entry {s!r}")
        sf = float(s)
        if not math.isfinite(sf) or sf <= 1e-6:
            raise GraftRegionError(f"vol.spacing must be finite and > 1e-6 mm, got {vol.spacing!r}")
    return vol


def _validate_label_map(mask: Any, vol: Volume, name: str) -> LabelMap:
    if not isinstance(mask, LabelMap):
        raise GraftRegionError(
            f"{name} must be a LabelMap carrying a validated voxel->LPS affine "
            f"(bare ndarray rejected), got {type(mask).__name__}"
        )
    if mask.shape != vol.data.shape:
        raise GraftRegionError(
            f"{name} shape {mask.shape} does not match volume shape {vol.data.shape}"
        )
    try:
        assert_affine_matches(mask.affine, vol.affine, name)
    except GeometryError as exc:
        raise GraftRegionError(f"{name} affine mismatch: {exc}") from exc
    return mask


@dataclass(frozen=True)
class RidgeProbe:
    """Research-only crest audit using references from the same scan.

    The ratio comes from dentistry/ridge.py (4934dc0). It is a configurable
    contrast heuristic, never a calibrated density or a floor detector.
    """

    config: SocketAuditConfig
    air_gv: float
    cancellous_gv: float
    cortical_ratio: float = 1.35

    def __post_init__(self) -> None:
        if not isinstance(self.config, SocketAuditConfig):
            raise GraftRegionError("Cần cấu hình khảo sát mào xương")
        for value in (self.air_gv, self.cancellous_gv, self.cortical_ratio):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise GraftRegionError("Cần các mốc GV và tỷ lệ hữu hạn")
        contrast = float(self.cancellous_gv) - float(self.air_gv)
        if not math.isfinite(contrast) or contrast <= 0 or self.cortical_ratio <= 1:
            raise GraftRegionError("Cần GV xương xốp > GV khí và tỷ lệ vỏ > 1")

    def can_assess_cap(self, bone_threshold: float | None) -> bool:
        """A threshold-derived mask must still admit non-cortical bone."""
        if bone_threshold is None:  # Independent binary mask, e.g. a manually drawn graft.
            return True
        cutoff = self.air_gv + self.cortical_ratio * (self.cancellous_gv - self.air_gv)
        return math.isfinite(cutoff) and cutoff > bone_threshold

    def crest_depth_mm(self, audit: SocketAudit, offset_mm: float, rbh_crest_mm: float) -> float:
        """Locate the peripheral entry along the implant axis, relative to the platform."""
        depth = audit.peripheral_bone_depth_mm - offset_mm
        # Compare the annulus with the central RBH entry. Allow one probe radius
        # for local relief (including a socket) and one axial sampling interval.
        # Never increase this window with the user-selected pull-back distance.
        window = self.config.probe_radius_mm + self.config.sample_step_mm
        mismatch = abs(depth - rbh_crest_mm)
        if not math.isfinite(mismatch) or mismatch > window:
            raise GraftRegionError(
                f"Mào khảo sát ở {depth:+.2f} mm so với platform, lệch quá {window:g} mm "
                f"so với mào RBH ({rbh_crest_mm:+.2f} mm). Kiểm tra lại khoảng lùi."
            )
        return depth

    def audit(self, bone: LabelMap, vol: Volume, site_lps, axis_lps) -> SocketAudit:
        """Start coronal to the crest. Keep all shell samples in the original FOV."""
        _validate_volume(vol)
        _validate_label_map(bone, vol, "bone")
        try:
            site = np.asarray(site_lps, dtype=float)
        except (TypeError, ValueError) as exc:
            raise GraftRegionError("Điểm bắt đầu khảo sát không hợp lệ") from exc
        if site.shape != (3,) or not np.isfinite(site).all():
            raise GraftRegionError("Cần điểm bắt đầu khảo sát hữu hạn trong CBCT_LPS")
        # Bound the entire disk sweep for any orientation, without a full float volume.
        center = vol.lps_to_index(site)[0]
        extent = math.hypot(self.config.search_depth_mm, self.config.probe_radius_mm)
        margin = extent * np.linalg.norm(np.linalg.inv(vol.affine[:3, :3]), axis=1)
        shape = np.asarray(bone.shape[::-1])
        if np.any(center < 0) or np.any(center > shape - 1):
            raise GraftRegionError("Điểm bắt đầu nằm ngoài FOV")
        lo = np.maximum(0, np.floor(center - margin)).astype(int)
        hi = np.minimum(shape, np.ceil(center + margin) + 1).astype(int)
        crop = tuple(slice(a, b) for a, b in zip(lo[::-1], hi[::-1]))
        affine = bone.affine.copy()
        affine[:3, 3] = vol.index_to_lps(lo)[0]
        local = LabelMap(bone.data[crop], affine)
        if vol.data.dtype.kind not in "fiu":
            raise GraftRegionError("Cần volume CBCT số")
        gray = vol.data[crop].astype(float, copy=False)
        ratio = (gray - self.air_gv) / (float(self.cancellous_gv) - float(self.air_gv))
        if not np.isfinite(ratio[local.data]).all():
            raise GraftRegionError("Thiếu giá trị xám trong vùng khảo sát")
        cortical = LabelMap(local.data & (ratio >= self.cortical_ratio), affine)
        try:
            return audit_extraction_socket(
                local, cortical, site_lps=site, apical_axis_lps=axis_lps, config=self.config,
            )
        except GeometryError as exc:
            raise GraftRegionError(str(exc)) from exc


class PlatformSupport(Enum):
    BONE = "bone"
    POSSIBLE_VOID = "possible_void"
    INDETERMINATE = "indeterminate"


def platform_support(bone: LabelMap, vol: Volume, site_lps, *, roi_lps=None,
                     air_threshold=None, bone_threshold=None) -> PlatformSupport:
    """Only a positive mask voxel can retain K11 bounds.

    The midpoint of the two preset GV references is a synthetic wording
    check only. A subthreshold value nearer the bone reference may represent
    cancellous bone. It cannot establish bone support or exclude a socket.
    """
    kji = np.floor(vol.lps_to_index(site_lps)[0, ::-1] + 0.5)
    if not np.all((kji >= 0) & (kji < bone.data.shape)):
        raise GraftRegionError("Platform nằm ngoài ảnh CBCT.")
    if roi_lps is not None:
        # A segmented mask is zero outside its ROI, even in intact bone.
        center = vol.index_to_lps(kji[::-1])[0]
        lo, hi = roi_lps
        points = np.asarray([site_lps, center])
        if not np.all((points >= lo) & (points <= hi)):
            raise GraftRegionError("Voxel tại platform nằm ngoài biên ROI. Mở rộng hộp ROI.")
    index = tuple(kji.astype(int))
    if bone.data[index]:
        return PlatformSupport.BONE
    if air_threshold is not None and bone_threshold is not None:
        gv = float(vol.data[index])
        if (air_threshold + bone_threshold) / 2 < gv < bone_threshold:
            return PlatformSupport.INDETERMINATE
    return PlatformSupport.POSSIBLE_VOID


def ridge_review_note(audit: SocketAudit | None, *, cap_assessable: bool = True,
                      crest_depth_mm: float | None = None, depth_mismatch: bool = False,
                      support: PlatformSupport | None = None) -> str:
    notes = ["ESTIMATED · cần bác sĩ duyệt"]
    if audit is None:
        notes.append("Chưa khảo sát vỏ mào và ổ nhổ răng")
    else:
        if crest_depth_mm is not None:
            notes.append(f"Mào khảo sát ở {crest_depth_mm:+.2f} mm so với platform (chiều dương về phía chóp)")
        if not cap_assessable:
            notes.append("Không đánh giá được vỏ mào vì ngưỡng vỏ không cao hơn ngưỡng xương")
        elif audit.missing_cortical_cap:
            notes.append("Nghi thiếu vỏ mào")
    if support is PlatformSupport.INDETERMINATE:
        notes.append("Platform ngoài mặt nạ xương, có thể là xương xốp. Cần kiểm tra trên lát cắt")
    if support is PlatformSupport.POSSIBLE_VOID or (audit is not None and audit.open_socket_suspected):
        warning = "Cần kiểm tra ổ nhổ răng"
        if support is PlatformSupport.POSSIBLE_VOID or depth_mismatch:
            warning += " — platform có thể nằm trong khoảng rỗng"
        notes.append(warning)
    return ". ".join(notes)


def _validate_closed_mesh(
    vertices: Any,
    faces: Any,
    *,
    min_size_mm: float,
    max_size_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a closed, watertight, outward-oriented 2-manifold triangle mesh."""
    min_mm, max_mm = _validate_size_bounds(min_size_mm, max_size_mm)

    if vertices is None or faces is None:
        raise GraftRegionError("vertices and faces must not be None")

    raw_v = np.asarray(vertices)
    if raw_v.dtype == np.dtype(bool) or np.iscomplexobj(raw_v):
        raise GraftRegionError(f"vertices must be real numeric coordinates, got dtype={raw_v.dtype}")
    try:
        v = np.ascontiguousarray(raw_v, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise GraftRegionError(f"Could not convert vertices to float64 array: {exc}") from exc

    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4:
        raise GraftRegionError(
            f"Closed graft mesh requires vertices with shape (N >= 4, 3), got {v.shape}"
        )
    if not np.all(np.isfinite(v)):
        raise GraftRegionError("Mesh vertices contain NaN or infinite coordinates")

    raw_f = np.asarray(faces)
    if raw_f.ndim != 2 or raw_f.shape[1] != 3 or len(raw_f) < 4:
        raise GraftRegionError(
            f"Closed graft mesh requires faces with shape (M >= 4, 3), got {raw_f.shape}"
        )
    if raw_f.dtype == np.dtype(bool) or not np.issubdtype(raw_f.dtype, np.integer):
        raise GraftRegionError(f"faces must have integer dtype, got {raw_f.dtype}")
    f = np.ascontiguousarray(raw_f, dtype=np.int64)
    n_verts = len(v)
    if int(f.min()) < 0 or int(f.max()) >= n_verts:
        raise GraftRegionError(
            f"Face vertex index out of bounds [0, {n_verts - 1}]: "
            f"min={int(f.min())}, max={int(f.max())}"
        )

    try:
        qc = check_mesh(v, f)
    except MeshError as exc:
        raise GraftRegionError(f"Mesh QC failed: {exc}") from exc

    if not qc.get("ok", False):
        raise GraftRegionError(
            f"Mesh failed QC: degenerate_faces={qc.get('degenerate_faces')}, "
            f"non_manifold_edges={qc.get('non_manifold_edges')}"
        )
    if int(qc["degenerate_faces"]) > 0 or int(qc["non_manifold_edges"]) > 0:
        raise GraftRegionError(
            f"Mesh has invalid geometry: degenerate_faces={qc['degenerate_faces']}, "
            f"non_manifold_edges={qc['non_manifold_edges']}"
        )

    try:
        check_units(v, min_extent_mm=min_mm, max_extent_mm=max_mm)
    except MeshError as exc:
        raise GraftRegionError(f"Mesh unit/size check failed: {exc}") from exc

    # Verify closed 2-manifold topology and consistent opposite half-edge winding:
    # every undirected edge must appear in exactly 2 faces with opposite directions (a->b, b->a).
    n_faces = len(f)
    directed = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]), axis=0)
    undirected = np.sort(directed, axis=1)

    if len(directed) % 2 != 0:
        raise GraftRegionError("Open or non-manifold mesh: odd number of half-edges")

    if n_verts < (1 << 32):
        u_keys = (undirected[:, 0].astype(np.uint64) << np.uint64(32)) | undirected[:, 1].astype(
            np.uint64
        )
        order = np.argsort(u_keys)
        sorted_u = u_keys[order]
        has_unpaired = bool(np.any(sorted_u[0::2] != sorted_u[1::2]))
        has_over_shared = len(sorted_u) > 2 and bool(np.any(sorted_u[1:-1:2] == sorted_u[2::2]))
    else:
        order = np.lexsort((undirected[:, 1], undirected[:, 0]))
        sorted_u2 = undirected[order]
        has_unpaired = bool(np.any(sorted_u2[0::2] != sorted_u2[1::2]))
        has_over_shared = len(sorted_u2) > 2 and bool(
            np.any(np.all(sorted_u2[1:-1:2] == sorted_u2[2::2], axis=1))
        )

    if has_unpaired or has_over_shared:
        raise GraftRegionError(
            "Mesh is not a closed watertight 2-manifold (boundary or non-manifold edges detected)"
        )

    idx0 = order[0::2]
    idx1 = order[1::2]
    if np.any(directed[idx0, 0] == directed[idx1, 0]):
        raise GraftRegionError(
            "Mesh has inconsistent face winding (adjacent faces share a same-direction half-edge)"
        )

    # Verify strictly positive outward signed volume (globally and per closed shell).
    v_shift = v - v.mean(axis=0, keepdims=True)
    face_vol6 = np.einsum(
        "ij,ij->i",
        v_shift[f[:, 0]],
        np.cross(v_shift[f[:, 1]], v_shift[f[:, 2]]),
    )
    extents = v.max(axis=0) - v.min(axis=0)
    max_extent = float(extents.max())
    vol_tol = 1e-12 * (max_extent ** 3)
    signed_vol = float(face_vol6.sum()) / 6.0
    if not math.isfinite(signed_vol) or signed_vol <= vol_tol:
        raise GraftRegionError(
            f"Mesh signed volume must be strictly positive (outward normals), got {signed_vol:.6g} mm^3"
        )

    f_a = idx0 % n_faces
    f_b = idx1 % n_faces
    adj = sparse.csr_matrix(
        (np.ones(len(f_a), dtype=np.int8), (f_a, f_b)),
        shape=(n_faces, n_faces),
    )
    n_comp, comp_labels = connected_components(adj, directed=False)
    if n_comp > 1:
        comp_vols = np.bincount(comp_labels, weights=face_vol6, minlength=n_comp) / 6.0
        if np.any(comp_vols <= vol_tol):
            raise GraftRegionError(
                "Disconnected mesh component has non-positive signed volume (inward or collapsed shell)"
            )

    return v, f


class _ClosedMeshPointTester:
    """Exact vectorized point-in-closed-mesh indicator with symmetric boundary weight.

    Evaluates ``int(Omega)`` via canonical coordinate-ordered 2D Simulation of Simplicity
    (SoS) ``+z`` ray-casting so shared edges, shared vertices, and silhouette edges satisfy
    exact Jordan-Brouwer parity without leaks or double-counting, then assigns symmetric
    surface weight ``0.5`` to points within ``tol`` (1e-9 mm) of ``dOmega`` (the unbiased
    solid-angle limit on smooth faces) so occupancy is strictly invariant under rigid
    rotations and axis flips (e.g. ``row_dir=(-1,0,0)``). Triangles are indexed in
    bounded-memory 2D XY grid CSR tables and queried in chunks.
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        v0_all = np.ascontiguousarray(vertices[faces[:, 0]], dtype=np.float64)
        v1_all = np.ascontiguousarray(vertices[faces[:, 1]], dtype=np.float64)
        v2_all = np.ascontiguousarray(vertices[faces[:, 2]], dtype=np.float64)

        nz_all = (v1_all[:, 0] - v0_all[:, 0]) * (v2_all[:, 1] - v0_all[:, 1]) - (
            v1_all[:, 1] - v0_all[:, 1]
        ) * (v2_all[:, 0] - v0_all[:, 0])
        non_vert = nz_all != 0.0
        if int(np.count_nonzero(non_vert)) < 2:
            raise GraftRegionError("Closed mesh has insufficient non-vertical triangles for ray-casting")

        v0 = np.ascontiguousarray(v0_all[non_vert], dtype=np.float64)
        v1 = np.ascontiguousarray(v1_all[non_vert], dtype=np.float64)
        v2 = np.ascontiguousarray(v2_all[non_vert], dtype=np.float64)
        nz_pos = nz_all[non_vert] > 0.0

        self._t_xmin = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
        self._t_xmax = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
        self._t_ymin = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
        self._t_ymax = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])
        self._t_zmax = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2])

        s_xmin = np.minimum(np.minimum(v0_all[:, 0], v1_all[:, 0]), v2_all[:, 0])
        s_xmax = np.maximum(np.maximum(v0_all[:, 0], v1_all[:, 0]), v2_all[:, 0])
        s_ymin = np.minimum(np.minimum(v0_all[:, 1], v1_all[:, 1]), v2_all[:, 1])
        s_ymax = np.maximum(np.maximum(v0_all[:, 1], v1_all[:, 1]), v2_all[:, 1])
        s_zmin = np.minimum(np.minimum(v0_all[:, 2], v1_all[:, 2]), v2_all[:, 2])
        s_zmax = np.maximum(np.maximum(v0_all[:, 2], v1_all[:, 2]), v2_all[:, 2])

        self._mx0 = float(s_xmin.min())
        self._mx1 = float(s_xmax.max())
        self._my0 = float(s_ymin.min())
        self._my1 = float(s_ymax.max())
        self._mz0 = float(s_zmin.min())
        self._mz1 = float(s_zmax.max())

        rx = self._mx1 - self._mx0
        ry = self._my1 - self._my0
        rz = self._mz1 - self._mz0
        if rx <= 0.0 or ry <= 0.0 or rz <= 0.0:
            raise GraftRegionError("Degenerate zero-extent mesh bounding box")

        max_extent = max(rx, ry, rz)
        self._surf_tol = min(_SURFACE_TOL_MM, 1e-6 * max_extent)
        self._surf_tol_sq = self._surf_tol * self._surf_tol

        # Precompute canonical coordinate-ordered edge descriptors for edges (v0->v1, v1->v2, v2->v0).
        edges_meta: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for u, w in ((v0, v1), (v1, v2), (v2, v0)):
            is_fwd = (u[:, 0] < w[:, 0]) | ((u[:, 0] == w[:, 0]) & (u[:, 1] < w[:, 1]))
            x_lo = np.where(is_fwd, u[:, 0], w[:, 0])
            y_lo = np.where(is_fwd, u[:, 1], w[:, 1])
            x_hi = np.where(is_fwd, w[:, 0], u[:, 0])
            y_hi = np.where(is_fwd, w[:, 1], u[:, 1])
            dx = x_hi - x_lo
            dy = y_hi - y_lo
            want_pos = is_fwd == nz_pos
            edges_meta.append((x_lo, y_lo, dx, dy, want_pos))
        self._edges = tuple(edges_meta)

        self._z0 = np.ascontiguousarray(v0[:, 2], dtype=np.float64)
        self._dz10 = np.ascontiguousarray(v1[:, 2] - v0[:, 2], dtype=np.float64)
        self._dz20 = np.ascontiguousarray(v2[:, 2] - v0[:, 2], dtype=np.float64)

        (
            self._nx,
            self._ny,
            self._inv_dx,
            self._inv_dy,
            self._cell_offsets,
            self._cell_counts,
            self._cell_tris,
        ) = _build_xy_grid(
            self._t_xmin,
            self._t_xmax,
            self._t_ymin,
            self._t_ymax,
            self._mx0,
            self._mx1,
            self._my0,
            self._my1,
        )

        # Precompute all-triangle descriptors & 2D XY grid for exact surface distance check.
        tol = self._surf_tol

        self._s_xmin_pad = s_xmin - tol
        self._s_xmax_pad = s_xmax + tol
        self._s_ymin_pad = s_ymin - tol
        self._s_ymax_pad = s_ymax + tol
        self._s_zmin_pad = s_zmin - tol
        self._s_zmax_pad = s_zmax + tol

        self._sv0 = v0_all
        self._sv1 = v1_all
        e1 = np.ascontiguousarray(v1_all - v0_all, dtype=np.float64)
        e2 = np.ascontiguousarray(v2_all - v0_all, dtype=np.float64)
        e12 = np.ascontiguousarray(v2_all - v1_all, dtype=np.float64)
        normals = np.cross(e1, e2)
        n_norm = np.linalg.norm(normals, axis=1)
        n_hat = normals / n_norm[:, None]

        self._se1 = e1
        self._se2 = e2
        self._se12 = e12
        self._snx = np.ascontiguousarray(n_hat[:, 0], dtype=np.float64)
        self._sny = np.ascontiguousarray(n_hat[:, 1], dtype=np.float64)
        self._snz = np.ascontiguousarray(n_hat[:, 2], dtype=np.float64)
        self._sa = np.einsum("ij,ij->i", e1, e1)
        self._sb = np.einsum("ij,ij->i", e1, e2)
        self._sc = np.einsum("ij,ij->i", e2, e2)
        self._s_len2_12 = np.einsum("ij,ij->i", e12, e12)
        det = self._sa * self._sc - self._sb * self._sb
        self._s_inv_det = 1.0 / det

        (
            self._s_nx,
            self._s_ny,
            self._s_inv_dx,
            self._s_inv_dy,
            self._s_offsets,
            self._s_counts,
            self._s_tris,
        ) = _build_xy_grid(
            s_xmin,
            s_xmax,
            s_ymin,
            s_ymax,
            self._mx0 - tol,
            self._mx1 + tol,
            self._my0 - tol,
            self._my1 + tol,
            pad=tol,
        )

    def _mark_on_surface(
        self,
        xf: np.ndarray,
        yf: np.ndarray,
        zf: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Assign symmetric weight 0.5 to points lying within ``self._surf_tol`` of any mesh face."""
        tol = self._surf_tol
        cand_mask = (
            (xf >= self._mx0 - tol)
            & (xf <= self._mx1 + tol)
            & (yf >= self._my0 - tol)
            & (yf <= self._my1 + tol)
            & (zf >= self._mz0 - tol)
            & (zf <= self._mz1 + tol)
        )
        cand_idx = np.flatnonzero(cand_mask)
        if cand_idx.size == 0:
            return

        ax = xf[cand_idx]
        ay = yf[cand_idx]
        az = zf[cand_idx]

        px_c = np.clip(
            np.floor((ax - (self._mx0 - tol)) * self._s_inv_dx).astype(np.int64),
            0,
            self._s_nx - 1,
        )
        py_c = np.clip(
            np.floor((ay - (self._my0 - tol)) * self._s_inv_dy).astype(np.int64),
            0,
            self._s_ny - 1,
        )
        cid = py_c * self._s_nx + px_c
        p_counts = self._s_counts[cid]

        nonzero = p_counts > 0
        if not bool(np.all(nonzero)):
            cand_idx = cand_idx[nonzero]
            if cand_idx.size == 0:
                return
            ax = ax[nonzero]
            ay = ay[nonzero]
            az = az[nonzero]
            cid = cid[nonzero]
            p_counts = p_counts[nonzero]

        n_cand = len(cand_idx)
        cum_pairs = np.cumsum(p_counts, dtype=np.int64)
        sv0_x = self._sv0[:, 0]
        sv0_y = self._sv0[:, 1]
        sv0_z = self._sv0[:, 2]

        c0 = 0
        while c0 < n_cand:
            base_pairs = int(cum_pairs[c0 - 1]) if c0 > 0 else 0
            c1 = int(np.searchsorted(cum_pairs, base_pairs + _MAX_PAIRS_PER_CHUNK, side="right"))
            if c1 <= c0:
                c1 = c0 + 1

            chunk_n = c1 - c0
            counts_c = p_counts[c0:c1]
            total_pairs = int(cum_pairs[c1 - 1]) - base_pairs
            starts_c = self._s_offsets[cid[c0:c1]]
            cum_c = cum_pairs[c0:c1] - base_pairs

            p_local = np.repeat(np.arange(chunk_n, dtype=np.int64), counts_c)
            within = np.arange(total_pairs, dtype=np.int64) - np.repeat(cum_c - counts_c, counts_c)
            t_idx = self._s_tris[np.repeat(starts_c, counts_c) + within]

            ax_c = ax[c0:c1]
            ay_c = ay[c0:c1]
            az_c = az[c0:c1]
            px = ax_c[p_local]
            py = ay_c[p_local]
            pz = az_c[p_local]

            keep = (
                (px >= self._s_xmin_pad[t_idx])
                & (px <= self._s_xmax_pad[t_idx])
                & (py >= self._s_ymin_pad[t_idx])
                & (py <= self._s_ymax_pad[t_idx])
                & (pz >= self._s_zmin_pad[t_idx])
                & (pz <= self._s_zmax_pad[t_idx])
            )
            if not bool(keep.any()):
                c0 = c1
                continue

            p_local = p_local[keep]
            t_idx = t_idx[keep]
            px = px[keep]
            py = py[keep]
            pz = pz[keep]

            dpx = px - sv0_x[t_idx]
            dpy = py - sv0_y[t_idx]
            dpz = pz - sv0_z[t_idx]
            plane_d = np.abs(dpx * self._snx[t_idx] + dpy * self._sny[t_idx] + dpz * self._snz[t_idx])
            near_plane = plane_d <= tol
            if not bool(near_plane.any()):
                c0 = c1
                continue

            p_local = p_local[near_plane]
            t_idx = t_idx[near_plane]
            dpx = dpx[near_plane]
            dpy = dpy[near_plane]
            dpz = dpz[near_plane]
            px = px[near_plane]
            py = py[near_plane]
            pz = pz[near_plane]

            e1_t = self._se1[t_idx]
            e2_t = self._se2[t_idx]
            r1 = dpx * e1_t[:, 0] + dpy * e1_t[:, 1] + dpz * e1_t[:, 2]
            r2 = dpx * e2_t[:, 0] + dpy * e2_t[:, 1] + dpz * e2_t[:, 2]
            inv_det = self._s_inv_det[t_idx]
            u = (self._sc[t_idx] * r1 - self._sb[t_idx] * r2) * inv_det
            v = (self._sa[t_idx] * r2 - self._sb[t_idx] * r1) * inv_det
            in_proj = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
            if bool(in_proj.any()):
                out[cand_idx[c0 + p_local[in_proj]]] = np.float32(0.5)

            rem = ~in_proj
            if bool(rem.any()):
                p_rem = p_local[rem]
                t_rem = t_idx[rem]
                pts_rem = np.column_stack((px[rem], py[rem], pz[rem]))
                d2_01 = _segment_dist_sq(pts_rem, self._sv0[t_rem], self._se1[t_rem], self._sa[t_rem])
                d2_02 = _segment_dist_sq(pts_rem, self._sv0[t_rem], self._se2[t_rem], self._sc[t_rem])
                d2_12 = _segment_dist_sq(
                    pts_rem, self._sv1[t_rem], self._se12[t_rem], self._s_len2_12[t_rem]
                )
                near_edge = np.minimum(np.minimum(d2_01, d2_02), d2_12) <= self._surf_tol_sq
                if bool(near_edge.any()):
                    out[cand_idx[c0 + p_rem[near_edge]]] = np.float32(0.5)

            c0 = c1

    def __call__(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        xa, ya, za = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            np.asarray(z, dtype=np.float64),
        )
        orig_shape = xa.shape
        xf = xa.ravel()
        yf = ya.ravel()
        zf = za.ravel()

        out = np.zeros(xf.size, dtype=np.float32)
        if xf.size == 0:
            return out.reshape(orig_shape)

        in_box = (
            (xf >= self._mx0)
            & (xf <= self._mx1)
            & (yf >= self._my0)
            & (yf <= self._my1)
            & (zf >= self._mz0)
            & (zf < self._mz1)
        )
        active_idx = np.flatnonzero(in_box)
        if active_idx.size > 0:
            ax = xf[active_idx]
            ay = yf[active_idx]
            az = zf[active_idx]

            px_c = np.clip(np.floor((ax - self._mx0) * self._inv_dx).astype(np.int64), 0, self._nx - 1)
            py_c = np.clip(np.floor((ay - self._my0) * self._inv_dy).astype(np.int64), 0, self._ny - 1)
            cid = py_c * self._nx + px_c
            p_counts = self._cell_counts[cid]

            nonzero = p_counts > 0
            if not bool(np.all(nonzero)):
                active_idx = active_idx[nonzero]
                ax = ax[nonzero]
                ay = ay[nonzero]
                az = az[nonzero]
                cid = cid[nonzero]
                p_counts = p_counts[nonzero]

            n_active = len(active_idx)
            if n_active > 0:
                cum_pairs = np.cumsum(p_counts, dtype=np.int64)
                e0_xlo, e0_ylo, e0_dx, e0_dy, e0_want = self._edges[0]
                e1_xlo, e1_ylo, e1_dx, e1_dy, e1_want = self._edges[1]
                e2_xlo, e2_ylo, e2_dx, e2_dy, e2_want = self._edges[2]

                c0 = 0
                while c0 < n_active:
                    base_pairs = int(cum_pairs[c0 - 1]) if c0 > 0 else 0
                    c1 = int(
                        np.searchsorted(cum_pairs, base_pairs + _MAX_PAIRS_PER_CHUNK, side="right")
                    )
                    if c1 <= c0:
                        c1 = c0 + 1

                    chunk_n = c1 - c0
                    counts_c = p_counts[c0:c1]
                    total_pairs = int(cum_pairs[c1 - 1]) - base_pairs
                    starts_c = self._cell_offsets[cid[c0:c1]]
                    cum_c = cum_pairs[c0:c1] - base_pairs

                    p_local = np.repeat(np.arange(chunk_n, dtype=np.int64), counts_c)
                    within = np.arange(total_pairs, dtype=np.int64) - np.repeat(
                        cum_c - counts_c, counts_c
                    )
                    t_idx = self._cell_tris[np.repeat(starts_c, counts_c) + within]

                    ax_c = ax[c0:c1]
                    ay_c = ay[c0:c1]
                    az_c = az[c0:c1]
                    px = ax_c[p_local]
                    py = ay_c[p_local]
                    pz = az_c[p_local]

                    keep = (
                        (px >= self._t_xmin[t_idx])
                        & (px <= self._t_xmax[t_idx])
                        & (py >= self._t_ymin[t_idx])
                        & (py <= self._t_ymax[t_idx])
                        & (pz < self._t_zmax[t_idx])
                    )
                    if not bool(keep.any()):
                        c0 = c1
                        continue

                    p_local = p_local[keep]
                    t_idx = t_idx[keep]
                    px = px[keep]
                    py = py[keep]
                    pz = pz[keep]

                    # Edge 0 (v0 -> v1; opposite vertex v2 -> barycentric weight w2)
                    dy0 = e0_dy[t_idx]
                    d0 = e0_dx[t_idx] * (py - e0_ylo[t_idx]) - dy0 * (px - e0_xlo[t_idx])
                    ok0 = ((d0 > 0.0) | ((d0 == 0.0) & (dy0 <= 0.0))) == e0_want[t_idx]
                    if not bool(ok0.any()):
                        c0 = c1
                        continue
                    p_local = p_local[ok0]
                    t_idx = t_idx[ok0]
                    px = px[ok0]
                    py = py[ok0]
                    pz = pz[ok0]
                    w2 = np.abs(d0[ok0])

                    # Edge 1 (v1 -> v2; opposite vertex v0 -> barycentric weight w0)
                    dy1 = e1_dy[t_idx]
                    d1 = e1_dx[t_idx] * (py - e1_ylo[t_idx]) - dy1 * (px - e1_xlo[t_idx])
                    ok1 = ((d1 > 0.0) | ((d1 == 0.0) & (dy1 <= 0.0))) == e1_want[t_idx]
                    if not bool(ok1.any()):
                        c0 = c1
                        continue
                    p_local = p_local[ok1]
                    t_idx = t_idx[ok1]
                    px = px[ok1]
                    py = py[ok1]
                    pz = pz[ok1]
                    w2 = w2[ok1]
                    w0 = np.abs(d1[ok1])

                    # Edge 2 (v2 -> v0; opposite vertex v1 -> barycentric weight w1)
                    dy2 = e2_dy[t_idx]
                    d2 = e2_dx[t_idx] * (py - e2_ylo[t_idx]) - dy2 * (px - e2_xlo[t_idx])
                    ok2 = ((d2 > 0.0) | ((d2 == 0.0) & (dy2 <= 0.0))) == e2_want[t_idx]
                    if not bool(ok2.any()):
                        c0 = c1
                        continue
                    p_local = p_local[ok2]
                    t_idx = t_idx[ok2]
                    pz = pz[ok2]
                    w2 = w2[ok2]
                    w0 = w0[ok2]
                    w1 = np.abs(d2[ok2])

                    w_sum = w0 + w1 + w2
                    valid = w_sum > 0.0
                    if not bool(valid.all()):
                        p_local = p_local[valid]
                        t_idx = t_idx[valid]
                        pz = pz[valid]
                        w1 = w1[valid]
                        w2 = w2[valid]
                        w_sum = w_sum[valid]
                        if p_local.size == 0:
                            c0 = c1
                            continue

                    z_hit = self._z0[t_idx] + (w1 * self._dz10[t_idx] + w2 * self._dz20[t_idx]) / w_sum
                    hit = z_hit > pz
                    if bool(hit.any()):
                        parity = (np.bincount(p_local[hit], minlength=chunk_n) & 1).astype(np.float32)
                        out[active_idx[c0:c1]] = parity

                    c0 = c1

        self._mark_on_surface(xf, yf, zf, out)
        return out.reshape(orig_shape)


def mesh_to_occupancy(
    vertices: np.ndarray,
    faces: np.ndarray,
    vol: Volume,
    *,
    supersample: int = 5,
    min_size_mm: float,
    max_size_mm: float,
) -> CroppedOccupancy:
    """Rasterize a closed, outward-oriented graft mesh onto ``vol`` as a :class:`CroppedOccupancy`.

    Parameters
    ----------
    vertices:
        Array of shape ``(N, 3)`` in ``CBCT_LPS`` (mm).
    faces:
        Integer triangle index array of shape ``(M, 3)``.
    vol:
        Target CBCT :class:`ivn.geom.dicom_io.Volume`.
    supersample:
        Sub-voxel grid subdivision per axis (``supersample^3`` samples per voxel).
    min_size_mm, max_size_mm:
        Mandatory explicit mesh extent bounds in mm (no hardcoded defaults).
    """
    ss = _validate_supersample(supersample)
    min_mm, max_mm = _validate_size_bounds(min_size_mm, max_size_mm)
    _validate_volume(vol)
    v, f = _validate_closed_mesh(vertices, faces, min_size_mm=min_mm, max_size_mm=max_mm)

    used_v = v[np.unique(f)]
    vmin = used_v.min(axis=0)
    vmax = used_v.max(axis=0)
    bbox_lps = (
        (float(vmin[0]), float(vmin[1]), float(vmin[2])),
        (float(vmax[0]), float(vmax[1]), float(vmax[2])),
    )

    # Fast fail-closed FOV overlap check in voxel index space (voxel cells span [-0.5, N - 0.5]).
    corners = np.array(
        [
            [x, y, z]
            for x in (vmin[0], vmax[0])
            for y in (vmin[1], vmax[1])
            for z in (vmin[2], vmax[2])
        ],
        dtype=np.float64,
    )
    ijk = vol.lps_to_index(corners)
    nk, nj, ni = vol.data.shape
    max_idx = np.array([ni - 0.5, nj - 0.5, nk - 0.5], dtype=np.float64)
    if bool(np.any(ijk.max(axis=0) < -0.5)) or bool(np.any(ijk.min(axis=0) > max_idx)):
        raise GraftRegionError("Graft mesh lies completely outside the CBCT volume FOV")

    region_fn = _ClosedMeshPointTester(v, f)
    try:
        occ = rasterize_occupancy(region_fn, vol, bbox_lps, supersample=ss)
    except GeometryError as exc:
        raise GraftRegionError(f"Failed to rasterize graft mesh occupancy: {exc}") from exc

    if occ.data.size == 0 or float(occ.sum(dtype=np.float64)) <= 0.0:
        raise GraftRegionError(
            "Graft mesh produced zero occupancy inside the CBCT volume FOV"
        )
    return occ


def load_graft_mesh_to_occupancy(
    mesh_path: str | os.PathLike[str] | PurePath,
    vol: Volume,
    *,
    supersample: int = 5,
    min_size_mm: float,
    max_size_mm: float,
) -> CroppedOccupancy:
    """Load a clinician-drawn STL/PLY/OBJ graft mesh via :mod:`ivn.mesh_io` and rasterize it."""
    ss = _validate_supersample(supersample)
    min_mm, max_mm = _validate_size_bounds(min_size_mm, max_size_mm)
    _validate_volume(vol)

    try:
        vertices, faces = load_mesh(mesh_path)
    except (MeshIOError, OSError) as exc:
        raise GraftRegionError(f"Failed to load graft mesh {mesh_path!r}: {exc}") from exc

    return mesh_to_occupancy(
        vertices,
        faces,
        vol,
        supersample=ss,
        min_size_mm=min_mm,
        max_size_mm=max_mm,
    )


def plan_graft_from_mesh(
    mesh_path_or_vf: str | os.PathLike[str] | PurePath | tuple[np.ndarray, np.ndarray],
    current_bone: LabelMap,
    vol: Volume,
    *,
    roi: LabelMap | None = None,
    supersample: int = 5,
    min_size_mm: float,
    max_size_mm: float,
    ridge: RidgeProbe | None = None,
    site_lps: tuple[float, float, float] | None = None,
    axis_lps: tuple[float, float, float] | None = None,
) -> tuple[CroppedMask, dict[str, Any]]:
    """Compute planned augmentation mask and volume from a clinician-drawn graft mesh.

    Forms ``TargetBone = CurrentBone union GraftRegion`` without allocating full-volume
    float arrays and delegates strictly to :func:`ivn.geom.geometry.planned_augmentation`.
    Supply the probe, coronal site and apical axis together for a labelled
    morphology review. Geometry-only callers retain the original volume dict.
    """
    ss = _validate_supersample(supersample)
    min_mm, max_mm = _validate_size_bounds(min_size_mm, max_size_mm)
    _validate_volume(vol)
    _validate_label_map(current_bone, vol, "current_bone")
    if roi is not None:
        _validate_label_map(roi, vol, "roi")
    audit = None
    if ridge is not None or site_lps is not None or axis_lps is not None:
        if not isinstance(ridge, RidgeProbe) or site_lps is None or axis_lps is None:
            raise GraftRegionError("Cần đủ ridge, site_lps và axis_lps")
        audit = ridge.audit(current_bone, vol, site_lps, axis_lps)

    if isinstance(mesh_path_or_vf, (str, os.PathLike, PurePath)):
        occ = load_graft_mesh_to_occupancy(
            mesh_path_or_vf,
            vol,
            supersample=ss,
            min_size_mm=min_mm,
            max_size_mm=max_mm,
        )
    elif isinstance(mesh_path_or_vf, tuple) and len(mesh_path_or_vf) == 2:
        vertices, faces = mesh_path_or_vf
        occ = mesh_to_occupancy(
            vertices,
            faces,
            vol,
            supersample=ss,
            min_size_mm=min_mm,
            max_size_mm=max_mm,
        )
    else:
        raise GraftRegionError(
            "mesh_path_or_vf must be a mesh file path (str/Path) or a (vertices, faces) 2-tuple, "
            f"got {type(mesh_path_or_vf).__name__}"
        )

    try:
        target = occ.union_with(current_bone)
        mask, info = planned_augmentation(target, current_bone, vol, roi=roi)
    except GeometryError as exc:
        raise GraftRegionError(f"Failed to compute planned graft augmentation: {exc}") from exc
    if audit is not None:
        info.update(ridge_audit=asdict(audit), cortical_ratio=ridge.cortical_ratio,
                    status="ESTIMATED", review_required=True, review_note=ridge_review_note(audit))
    return mask, info


_AUG_INT_SCALAR_TYPES = frozenset(
    {
        int,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintc,
        np.longlong,
        np.ulonglong,
    }
)
_AUG_REAL_SCALAR_TYPES = _AUG_INT_SCALAR_TYPES | frozenset(
    {
        float,
        np.float16,
        np.float32,
        np.float64,
    }
)
_AUG_MAX_VERTICES = 2_000_000
_AUG_MAX_FACES = 4_000_000
_AUG_MAX_VIALS = 1_000_000
_AUG_MAX_GRID_DIM = 2048
_AUG_MAX_COORD = math.sqrt(np.finfo(float).max)
_AUG_LOG_36_PI = math.log(36.0 * math.pi)
_AUG_ISOPERIMETRIC_TOL_LOG = math.log(1.0 + 1e-6)


def _aug_strict_float(value: object) -> float:
    """Coerce plain int/float or standard NumPy real scalar to finite float; reject bool/subclasses."""
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValueError("Expected finite real scalar (not bool)")
    if type(value) is np.ndarray:
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise ValueError("Expected scalar numeric value")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("Expected finite real scalar (not bool)")
    if type(value) not in _AUG_REAL_SCALAR_TYPES:
        raise ValueError("Expected plain int/float or standard NumPy numeric scalar")
    out = float(value)
    if type(out) is not float or not math.isfinite(out):
        raise ValueError("Expected finite float64 scalar")
    return out


def _aug_strict_int(value: object) -> int:
    """Coerce plain int or standard NumPy integer scalar to int; reject bool/subclasses/overflow."""
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValueError("Expected integer scalar (not bool)")
    if type(value) is np.ndarray:
        if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
            raise ValueError("Expected scalar integer value")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("Expected integer scalar (not bool)")
    if type(value) not in _AUG_INT_SCALAR_TYPES:
        raise ValueError("Expected plain int or standard NumPy integer scalar")
    out = int(value)
    if out < 0 or out > np.iinfo(np.int64).max:
        raise ValueError("Integer index out of int64 range")
    return out


def _check_augmentation_id(value: object) -> None:
    """Only short ASCII technical tokens may enter a draft summary (0 PHI/F06 echo)."""
    import re
    import unicodedata
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density

    if value is None:
        return
    if (
        type(value) is not str
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", value)
        or any(
            ord(ch) < 32
            or ord(ch) >= 127
            or unicodedata.category(ch) in {"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"}
            for ch in value
        )
        or ".." in value
        or value.endswith(".")
    ):
        raise GraftRegionError("Invalid technical identifier")
    compact = re.sub(r"[^A-Za-z0-9]+", "", value).lower()
    if (
        re.search(r"\d{9,}", value)
        or re.search(r"\d{9,}", compact)
        or re.search(
            r"(?<!\d)(?:(?:19|20)\d{2}[-_./](?:0?[1-9]|1[0-2])[-_./](?:0?[1-9]|[12]\d|3[01])"
            r"|(?:0?[1-9]|[12]\d|3[01])[-_./](?:0?[1-9]|1[0-2])[-_./](?:19|20)\d{2})(?!\d)",
            value,
            re.ASCII,
        )
        or re.search(
            r"(?<![0-9])(?:0008|0010|0012|0018|0020|0028|0032|0038|0040|0042)[,:._\-/\s]{0,2}[0-9a-f]{4}(?![0-9a-f])",
            value,
            re.IGNORECASE | re.ASCII,
        )
        or any(tag.lower() in compact for tag in _GUARD_DICOM_TAGS)
        or re.search(
            r"(?:patient|mrn|dob|birthdate|birthtime|dateofbirth|"
            r"fullname|firstname|lastname|givenname|familyname|surname|nationalid|passport|"
            r"accessionnumber|accessionnum|accession|studyid|studyinstanceuid|"
            r"seriesinstanceuid|sopinstanceuid|issuerofpatientid|"
            r"referringphysician|performingphysician|institutionname|medicalrecord|"
            r"operatorsname|operatorname|deviceserialnumber|"
            r"requestedprocedureid|scheduledprocedurestepid|performedprocedurestepid|"
            r"procedurestepid|scheduledprocedurestep|performedprocedurestep|admissionid|"
            r"ngaysinh|hovaten|hoten|benhnhan|tenbn|sobenhan|benhan|sohoso|"
            r"sodienthoai|dienthoai|diachi|cancuoc|chungminh|bhyt|"
            r"cccd|cmnd|sdt|ssn|phone|email|address|"
            r"hounsfield|misch|lekholm|zarb|calibrated|bonedensity|matdoxuong|tytrongxuong|"
            r"giatrixam|giatridoxam|giatrianhxam|trungbinhxam|anhxam|dosangxam|"
            r"doxam|mucxam|mucdoxam|thangxam|thangdoxam|cuongdoxam|chisoxam|matdoxam|"
            r"matdodinhluong|donvihu|giatrihu|chisohu|"
            r"density[0-9]+|"
            r"(?:gray|grey)scale[0-9]*|(?:gray|grey)[0-9]+|[0-9]+(?:gray|grey)(?![a-z])|"
            r"(?:gray|grey)(?:value|val|mean|min|max|std|median|avg|score|raw)[0-9]*|"
            r"(?:hu|gv)(?:value|val|mean|min|max|std|median|avg|score|raw)[0-9]*|"
            r"(?:value|val|mean|min|max|std|median|avg|score|raw)(?:hu|gv)[0-9]*)",
            compact,
            re.ASCII,
        )
        or re.search(
            r"(?:^|[^A-Za-z0-9]|_)(?:bn|(?:nan|inf|infinity|true|false|none|null)(?![A-Za-z0-9]))",
            value,
            re.IGNORECASE | re.ASCII,
        )
        or re.search(
            r"(?:^|[^A-Za-z])(?:hu|gv)(?![A-Za-z])|h[-_.]+u(?![A-Za-z])",
            value,
            re.IGNORECASE | re.ASCII,
        )
        or re.search(
            r"(?:hu|gv)\d+|\d+(?:hu|gv)(?![a-z])",
            compact,
            re.ASCII,
        )
        or re.search(
            r"(?:^|[^A-Za-z0-9])d[-_.\s]*[1-5](?![A-Za-z0-9])|(?<![0-9])d[1-5](?![A-Za-z0-9])"
            r"|(?:^|[^A-Za-z0-9])xam[-_.\s]*[0-9]+",
            value,
            re.IGNORECASE | re.ASCII,
        )
        or re.search(r"bn\d+", compact, re.ASCII)
    ):
        raise GraftRegionError("Invalid technical identifier")
    try:
        _guard_validate_clean_identifier(
            value,
            field_name="identifier",
            ascii_only=True,
            max_len=64,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except _PhiF06GuardError:
        raise GraftRegionError("Invalid technical identifier") from None
    try:
        reject_quantitative_density(value)
    except BoneQualityError:
        raise GraftRegionError("Invalid technical identifier") from None


def _augmentation_table(values: object, *, indices: bool = False, grid: bool = False) -> np.ndarray:
    """Validate original 2-D numeric container elements before NumPy can coerce bools or overflow."""
    from collections.abc import Iterable, Mapping

    if values is None or isinstance(values, (bool, np.bool_, str, bytes, bytearray, Mapping, set, np.ma.MaskedArray)):
        raise ValueError("Expected 2-D numeric container")
    max_rows = _AUG_MAX_GRID_DIM if grid else (_AUG_MAX_FACES if indices else _AUG_MAX_VERTICES)
    min_rows = 3 if grid else 4

    if type(values) is np.ndarray:
        raw = values
        if raw.ndim != 2:
            raise ValueError("Expected 2-D array")
        n_rows, n_cols = int(raw.shape[0]), int(raw.shape[1])
        if grid:
            if not (3 <= n_rows <= _AUG_MAX_GRID_DIM and 3 <= n_cols <= _AUG_MAX_GRID_DIM):
                raise ValueError("Invalid grid dimensions")
        else:
            if not (min_rows <= n_rows <= max_rows and n_cols == 3):
                raise ValueError("Invalid triangle mesh dimensions")
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise ValueError("Boolean arrays are unsupported")
        if raw.dtype == object:
            conv = _aug_strict_int if indices else _aug_strict_float
            rows = [[conv(c) for c in row] for row in raw]
            data = np.asarray(rows, dtype=np.int64 if indices else np.float64)
        else:
            if raw.dtype.kind not in ("iu" if indices else "iuf"):
                raise ValueError("Expected numeric array")
            if indices and raw.dtype.kind == "u" and int(raw.max()) > np.iinfo(np.int64).max:
                raise ValueError("Unsigned index exceeds int64 range")
            data = raw.astype(np.int64 if indices else np.float64, copy=False)
    else:
        if not isinstance(values, Iterable):
            raise ValueError("Expected 2-D iterable")
        conv = _aug_strict_int if indices else _aug_strict_float
        rows_list: list = []
        expected_cols: int | None = None if grid else 3
        for r_idx, row in enumerate(values):
            if r_idx >= max_rows:
                raise ValueError("Container row count exceeds limit")
            if row is None or isinstance(row, (bool, np.bool_, str, bytes, bytearray, Mapping, set, np.ma.MaskedArray)):
                raise ValueError("Expected numeric row")
            if type(row) is np.ndarray:
                if row.ndim != 1 or row.dtype == bool or row.dtype.kind == "b":
                    raise ValueError("Expected 1-D non-bool row")
                if row.dtype == object:
                    parsed = [conv(c) for c in row]
                elif row.dtype.kind in ("iu" if indices else "iuf"):
                    if indices and row.dtype.kind == "u" and len(row) > 0 and int(row.max()) > np.iinfo(np.int64).max:
                        raise ValueError("Unsigned index exceeds int64 range")
                    parsed = [conv(c) for c in row.tolist()]
                else:
                    raise ValueError("Expected numeric row dtype")
            elif isinstance(row, Iterable):
                parsed = []
                col_cap = _AUG_MAX_GRID_DIM if grid else 3
                for c_idx, c in enumerate(row):
                    if c_idx >= col_cap:
                        raise ValueError("Row length exceeds limit")
                    parsed.append(conv(c))
            else:
                raise ValueError("Expected iterable row")
            if expected_cols is None:
                if not (3 <= len(parsed) <= _AUG_MAX_GRID_DIM):
                    raise ValueError("Invalid grid column count")
                expected_cols = len(parsed)
            elif len(parsed) != expected_cols:
                raise ValueError("Ragged or invalid row width")
            rows_list.append(parsed)
        if len(rows_list) < min_rows:
            raise ValueError("Insufficient rows")
        data = np.asarray(rows_list, dtype=np.int64 if indices else np.float64)

    if not indices and (not np.isfinite(data).all() or float(np.max(np.abs(data))) > _AUG_MAX_COORD):
        raise ValueError("Invalid measurement range")
    return np.ascontiguousarray(data, dtype=np.int64 if indices else np.float64)


def _check_packing(fraction: object, overfill: object, unit: object, *, strict_float: bool = False) -> tuple[float, float, float]:
    if strict_float:
        if any(type(x) is not float or not math.isfinite(x) for x in (fraction, overfill, unit)):
            raise GraftRegionError("Invalid particulate packing parameters")
        f_val, o_val, u_val = float(fraction), float(overfill), float(unit)
    else:
        try:
            f_val = _aug_strict_float(fraction)
            o_val = _aug_strict_float(overfill)
            u_val = _aug_strict_float(unit)
        except (TypeError, ValueError, OverflowError):
            raise GraftRegionError("Invalid particulate packing parameters") from None
    if not (0.0 < f_val <= 1.0) or not (1.0 <= o_val <= 5.0) or u_val <= 0.0:
        raise GraftRegionError("Invalid particulate packing parameters")
    return f_val, o_val, u_val


def _vial_count(amount: float, unit: float) -> int:
    ratio = amount / unit
    if not math.isfinite(ratio) or ratio <= 0.0 or not math.isfinite(ratio - 1e-12):
        raise GraftRegionError("Vial count outside numeric range")
    if ratio - 1e-12 > float(_AUG_MAX_VIALS):
        raise GraftRegionError("Vial count exceeds safe numeric cap")
    count = max(1, int(math.ceil(ratio - 1e-12)))
    if count > _AUG_MAX_VIALS:
        raise GraftRegionError("Vial count exceeds safe numeric cap")
    return count


@dataclass(frozen=True)
class ParticulateGraftEstimate:
    """Geometric bulk and solid volumes. Mass would additionally require density."""

    volume_mm3: float
    surface_area_mm2: float
    volume_cc: float
    bulk_packing_fraction: float
    overfill_factor: float
    vial_unit_cc: float
    dispensed_graft_cc: float
    particulate_solid_cc: float
    void_space_cc: float
    min_vials_required: int
    n_components: int
    euler_characteristic: int
    defect_id: str | None = None

    def __post_init__(self) -> None:
        ParticulateGraftEstimate.validate(self)

    def validate(self) -> None:
        if type(self) is not ParticulateGraftEstimate:
            raise GraftRegionError("Invalid graft estimate fields")
        inst_dict = object.__getattribute__(self, "__dict__")
        if (
            type(inst_dict) is not dict
            or any(type(k) is not str for k in inst_dict)
            or set(inst_dict.keys()) != _PARTICULATE_GRAFT_FIELD_NAMES
        ):
            raise GraftRegionError("Invalid graft estimate fields")
        _check_augmentation_id(self.defect_id)
        _check_packing(self.bulk_packing_fraction, self.overfill_factor, self.vial_unit_cc, strict_float=True)
        positive = (
            self.volume_mm3,
            self.surface_area_mm2,
            self.volume_cc,
            self.dispensed_graft_cc,
            self.particulate_solid_cc,
        )
        if (
            any(type(x) is not float or not math.isfinite(x) or x <= 0.0 for x in positive)
            or type(self.void_space_cc) is not float
            or not math.isfinite(self.void_space_cc)
            or self.void_space_cc < 0.0
        ):
            raise GraftRegionError("Invalid graft volumes or area")
        # 3D isoperimetric bound: 36 * pi * V^2 <= A^3 * (1 + 1e-6), evaluated in log space (overflow-safe).
        if (
            _AUG_LOG_36_PI + 2.0 * math.log(self.volume_mm3)
            > 3.0 * math.log(self.surface_area_mm2) + _AUG_ISOPERIMETRIC_TOL_LOG
        ):
            raise GraftRegionError("Graft volume violates 3D isoperimetric surface-area bound")
        if (
            type(self.n_components) is not int
            or not (1 <= self.n_components <= _AUG_MAX_FACES)
            or type(self.euler_characteristic) is not int
            or self.euler_characteristic % 2 != 0
            or self.euler_characteristic > 2 * self.n_components
            or abs(self.euler_characteristic) > 4 * _AUG_MAX_FACES
            or type(self.min_vials_required) is not int
            or not (1 <= self.min_vials_required <= _AUG_MAX_VIALS)
        ):
            raise GraftRegionError("Invalid graft counts or topology")
        cc = self.volume_mm3 / 1000.0
        dispensed = cc * self.overfill_factor
        solid = dispensed * self.bulk_packing_fraction
        void = dispensed - solid
        if (
            not (math.isfinite(cc) and math.isfinite(dispensed) and math.isfinite(solid) and math.isfinite(void))
            or self.volume_cc != cc
            or self.dispensed_graft_cc != dispensed
            or self.particulate_solid_cc != solid
            or self.void_space_cc != void
            or self.min_vials_required != _vial_count(dispensed, self.vial_unit_cc)
        ):
            raise GraftRegionError("Inconsistent particulate graft estimate")


_PARTICULATE_GRAFT_FIELD_NAMES = frozenset(ParticulateGraftEstimate.__dataclass_fields__.keys())


def _particulate_geometry(vertices: np.ndarray, faces: np.ndarray) -> tuple[float, float, int, int]:
    from ivn.mesh_ops import mesh_topology_report
    from ivn.mesh_selfint import self_intersections

    topology = mesh_topology_report(vertices, faces)
    if (
        not topology.is_closed_manifold
        or topology.n_index_degenerate_faces
        or topology.n_zero_area_faces
        or topology.n_unreferenced_vertices
        or topology.n_duplicate_vertices
    ):
        raise GraftRegionError("Expected a closed, consistently oriented triangle manifold")

    # With pinched vertices excluded by the topology report, vertex and face
    # connectivity give the same shells. Group once even for many small shells.
    components = topology.n_components
    if components == 1:
        groups = (faces,)
    else:
        edges = faces.reshape(-1), np.roll(faces, -1, axis=1).reshape(-1)
        graph = sparse.csr_matrix(
            (np.ones(faces.size, dtype=np.int8), edges),
            shape=(len(vertices), len(vertices)),
        )
        count, labels = connected_components(graph, directed=False)
        if count != components:
            raise GraftRegionError("Inconsistent graft connectivity")
        face_labels = labels[faces[:, 0]]
        cuts = np.cumsum(np.bincount(face_labels))[:-1]
        groups = np.split(faces[np.argsort(face_labels, kind="stable")], cuts)

    volumes = []
    areas = []
    comp_meta = []
    for group in groups:
        u_idx, inv_idx = np.unique(group, return_inverse=True)
        u_pts = vertices[u_idx]
        center = u_pts.mean(axis=0)
        resid = (u_pts - center).mean(axis=0)
        if np.all(np.isfinite(resid)):
            center = center + resid
        v_rel = np.ascontiguousarray(u_pts - center, dtype=np.float64)
        f_loc = np.ascontiguousarray(inv_idx.reshape(-1, 3), dtype=np.int64)
        a, b, c = v_rel[f_loc[:, 0]], v_rel[f_loc[:, 1]], v_rel[f_loc[:, 2]]
        volume = math.fsum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0
        area = 0.5 * math.fsum(np.linalg.norm(np.cross(b - a, c - a), axis=1))
        if not math.isfinite(volume) or volume <= 0.0 or not math.isfinite(area) or area <= 0.0:
            raise GraftRegionError("Each graft shell must enclose positive signed volume")
        # Reject intra-component geometric self-intersections on centroid-shifted coords (SE(3)-accurate).
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            n_si, _ = self_intersections(v_rel, f_loc, check_patch=True)
        if int(n_si) > 0:
            raise GraftRegionError("Self-intersecting graft shell is not permitted")
        volumes.append(volume)
        areas.append(area)
        comp_meta.append((center, v_rel, f_loc, u_pts.min(axis=0), u_pts.max(axis=0), u_pts[0]))

    # Reject cross-component geometric overlap or nested containment while preserving disjoint shells.
    if len(comp_meta) >= 2:
        testers: dict[int, _ClosedMeshPointTester] = {}
        for i in range(len(comp_meta)):
            ci, vi_rel, fi_loc, loi, hii, pti = comp_meta[i]
            for j in range(i + 1, len(comp_meta)):
                cj, vj_rel, fj_loc, loj, hij, ptj = comp_meta[j]
                if not (bool(np.all(loi <= hij)) and bool(np.all(loj <= hii))):
                    continue
                pair_center = 0.5 * (ci + cj)
                vi_pair = vi_rel + (ci - pair_center)
                vj_pair = vj_rel + (cj - pair_center)
                v_pair = np.ascontiguousarray(np.vstack((vi_pair, vj_pair)), dtype=np.float64)
                f_pair = np.ascontiguousarray(np.vstack((fi_loc, fj_loc + len(vi_pair))), dtype=np.int64)
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    n_pair_si, _ = self_intersections(v_pair, f_pair, check_patch=True)
                if int(n_pair_si) > 0:
                    raise GraftRegionError("Overlapping graft shells are not permitted")
                if i not in testers:
                    testers[i] = _ClosedMeshPointTester(vi_rel, fi_loc)
                if j not in testers:
                    testers[j] = _ClosedMeshPointTester(vj_rel, fj_loc)
                q_i_in_j = pti - cj
                q_j_in_i = ptj - ci
                if (
                    float(testers[j](q_i_in_j[0], q_i_in_j[1], q_i_in_j[2])) > 0.0
                    or float(testers[i](q_j_in_i[0], q_j_in_i[1], q_j_in_i[2])) > 0.0
                ):
                    raise GraftRegionError("Nested graft shells are not permitted")

    total_vol = math.fsum(volumes)
    total_area = math.fsum(areas)
    if not (math.isfinite(total_vol) and total_vol > 0.0 and math.isfinite(total_area) and total_area > 0.0):
        raise GraftRegionError("Graft mesh volume or surface area non-finite")
    return (total_vol, total_area, components, topology.euler_characteristic)


def estimate_particulate_graft_volume_and_mass(
    vertices_lps,
    faces,
    *,
    bulk_packing_fraction: float,
    overfill_factor: float,
    vial_unit_cc: float,
    defect_id: str | None = None,
) -> ParticulateGraftEstimate:
    """Measure disjoint outward-wound graft shells in CBCT_LPS mm and estimate vial usage."""
    _check_augmentation_id(defect_id)
    packing, overfill, unit_cc = _check_packing(bulk_packing_fraction, overfill_factor, vial_unit_cc)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            vertices = _augmentation_table(vertices_lps)
            triangles = _augmentation_table(faces, indices=True)
            volume, area, count, chi = _particulate_geometry(vertices, triangles)
    except GraftRegionError:
        raise
    except (MeshError, ArithmeticError, TypeError, ValueError, IndexError):
        raise GraftRegionError("Invalid graft mesh or numeric range") from None
    cc = volume / 1000.0
    dispensed = cc * overfill
    solid = dispensed * packing
    void = dispensed - solid
    if not all(math.isfinite(x) for x in (cc, dispensed, solid, void)) or cc <= 0.0 or dispensed <= 0.0 or solid <= 0.0 or void < 0.0:
        raise GraftRegionError("Graft volume computation overflowed or underflowed")
    estimate = ParticulateGraftEstimate(
        volume_mm3=volume,
        surface_area_mm2=area,
        volume_cc=cc,
        bulk_packing_fraction=packing,
        overfill_factor=overfill,
        vial_unit_cc=unit_cc,
        dispensed_graft_cc=dispensed,
        particulate_solid_cc=solid,
        void_space_cc=void,
        min_vials_required=_vial_count(dispensed, unit_cc),
        n_components=count,
        euler_characteristic=chi,
        defect_id=defect_id,
    )
    ParticulateGraftEstimate.validate(estimate)
    return estimate
