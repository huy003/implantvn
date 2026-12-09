"""Batch geometry evaluation helpers for multi-pose implant planning.

Single-source-of-truth accelerator layer living inside ``ivn.geom``:
- ``BatchClearanceEvaluator`` shares one ROI-cropped 3D Euclidean Distance Transform
  per risk structure across a batch of candidate implants using ``_edt_3d_low_mem``
  (~20 B/voxel peak, bit-for-bit identical to SciPy ``distance_transform_edt``) and
  certifying every query with the exact wall-gap condition
  ``min_wall_gap > d.min() + cell_diag + 1e-9`` (same mathematical proof as
  ``ivn.geom.geometry.clearance_to_structure``). When the caller's ROI exceeds the
  voxel budget (e.g. a full 400^3 CBCT ROI), an on-demand local certified crop is
  cached lazily (<= ~12 MiB peak) and any uncertified / distant query falls back
  directly to ``ivn.geom.geometry.clearance_to_structure``.
- ``surface_containment_ratio`` evaluates the fraction of ``implant_surface_points``
  inside a bone ``LabelMap`` via direct O(N) nearest-voxel lookup with zero 3D copy.

Memory & portability guarantees:
- Never allocates full-volume float/uint8 arrays (< 1/4 of 400^3 float32 = 61 MiB
  and 16 GB RAM safe on 600^3 CBCT).
- Python 3.9+ and NumPy 1.26+ compatible, cross-platform (Windows & macOS).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .dicom_io import Volume
from .geometry import (
    _EDT_INITIAL_MARGIN_MM,
    _DEFAULT_SURFACE_STEP_MM,
    Implant,
    _edt_3d_low_mem,
    _sample_mask_order0_hit,
    _structure_inside_implant,
    _unpack_mask,
    clearance_to_structure,
    conservative_clearance_bound_mm,
    implant_surface_points,
)
from .grid import GeometryError, LabelMap

# ~39 MiB peak with _edt_3d_low_mem (~20 B/voxel), well below 1/4 of 400^3 float32 (~61 MiB).
_MAX_BATCH_EDT_VOXELS = 2_000_000
# ~11.8 MiB peak (~4.6 MiB retained) for lazy per-site crop when caller ROI exceeds budget.
_LAZY_BATCH_EDT_VOXELS = 600_000
_LAZY_BATCH_MARGIN_MM = 8.0


class BatchClearanceEvaluator:
    """ROI-cropped batch EDT accelerator equivalent to ``clearance_to_structure``.

    For every valid implant pose, ``measure(...)`` returns the exact same dictionary
    (bit-identical ``value_mm``, ``value_after_budget_mm``, ``collision``,
    ``interior_overlap``, ``contact_within_discretization``, ``discretization_mm``,
    and ``closest_implant_point_lps``) and raises the exact same ``GeometryError``
    conditions as ``ivn.geom.geometry.clearance_to_structure``.

    Exactness certificate (see ``clearance_to_structure`` for the full proof):
    For any cached sub-box ``C = [lo_k, hi_k) x [lo_j, hi_j) x [lo_i, hi_i)`` containing
    at least one structure voxel and enclosing all 8 trilinear cell corners of every
    surface sample in ``Q = [q_k0..q_k1] x [q_j0..q_j1] x [q_i0..q_i1]``, the physical
    wall gap ``g = min_wall_gap(C, Q)`` bounds from below the LPS mm distance from any
    voxel in ``Q`` to any exterior voxel in ``V \\ C`` (FOV-clipped faces have no exterior
    voxels and contribute ``+inf``). Because the full-volume EDT is 1-Lipschitz with
    cell diagonal ``cell_diag = sqrt(sx^2 + sy^2 + sz^2)`` under any orthonormal oblique
    affine ``A[:3, :3] = R @ diag(sx, sy, sz)``, certifying ``g > d_min + cell_diag + 1e-9``
    guarantees ``min(d_C) == min(d_full)`` and ``argmin(d_C) == argmin(d_full)`` exactly
    (0.0 error, ``<= 1e-9``).
    """

    def __init__(
        self,
        structure: LabelMap | np.ndarray,
        vol: Volume,
        roi_bbox_ijk: tuple[tuple[int, int, int], tuple[int, int, int]],
        *,
        structure_name: str,
        mask_affine: np.ndarray | None = None,
        max_edt_voxels: int = _MAX_BATCH_EDT_VOXELS,
    ) -> None:
        if (
            isinstance(max_edt_voxels, bool)
            or not isinstance(max_edt_voxels, (int, np.integer))
            or int(max_edt_voxels) < 0
        ):
            raise GeometryError(
                f"max_edt_voxels phải là số nguyên >= 0, nhận {max_edt_voxels!r}"
            )

        struct_mask = _unpack_mask(
            structure, vol, structure_name, mask_affine=mask_affine, require_bool=True
        )
        self._structure_lm: LabelMap = (
            structure if isinstance(structure, LabelMap) else LabelMap(struct_mask, vol.affine.copy())
        )
        self._struct_mask: np.ndarray = struct_mask
        self._vol: Volume = vol
        self._structure_name: str = structure_name
        self._is_empty: bool = not bool(struct_mask.any())
        self._max_edt_voxels: int = int(max_edt_voxels)

        nk, nj, ni = struct_mask.shape
        (raw_lo_i, raw_lo_j, raw_lo_k), (raw_hi_i, raw_hi_j, raw_hi_k) = roi_bbox_ijk
        lo_i = max(0, min(ni, int(raw_lo_i)))
        lo_j = max(0, min(nj, int(raw_lo_j)))
        lo_k = max(0, min(nk, int(raw_lo_k)))
        hi_i = max(lo_i, min(ni, int(raw_hi_i)))
        hi_j = max(lo_j, min(nj, int(raw_hi_j)))
        hi_k = max(lo_k, min(nk, int(raw_hi_k)))
        self._roi_bounds_kji: tuple[int, int, int, int, int, int] = (
            lo_k,
            hi_k,
            lo_j,
            hi_j,
            lo_i,
            hi_i,
        )

        sx, sy, sz = vol.spacing
        self._cell_diag: float = math.sqrt(sx * sx + sy * sy + sz * sz)

        self._sub_edt: np.ndarray | None = None
        self._lazy_edt: np.ndarray | None = None
        self._lazy_bounds_kji: tuple[int, int, int, int, int, int] | None = None
        if not self._is_empty and hi_k > lo_k and hi_j > lo_j and hi_i > lo_i:
            sub = struct_mask[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i]
            if int(sub.size) <= self._max_edt_voxels and bool(sub.any()):
                self._sub_edt = _edt_3d_low_mem(sub, vol.spacing)

    @property
    def is_empty(self) -> bool:
        """True if the structure mask contains zero foreground voxels."""
        return self._is_empty

    @property
    def uses_batch_edt(self) -> bool:
        """True if an ROI-cropped EDT cache (precomputed or lazy) is active."""
        return (self._sub_edt is not None) or (self._lazy_edt is not None)

    @property
    def structure_name(self) -> str:
        return self._structure_name

    def _cropped_box_around_q(
        self,
        q_bounds: tuple[int, int, int, int, int, int],
        margin_mm: float,
    ) -> tuple[int, int, int, int, int, int]:
        q_k0, q_k1, q_j0, q_j1, q_i0, q_i1 = q_bounds
        nk, nj, ni = self._vol.data.shape
        sx, sy, sz = self._vol.spacing
        pk = int(math.ceil(margin_mm / sz))
        pj = int(math.ceil(margin_mm / sy))
        pi = int(math.ceil(margin_mm / sx))
        return (
            max(0, q_k0 - pk),
            min(nk, q_k1 + pk + 1),
            max(0, q_j0 - pj),
            min(nj, q_j1 + pj + 1),
            max(0, q_i0 - pi),
            min(ni, q_i1 + pi + 1),
        )

    def _try_eval_cached_edt(
        self,
        edt: np.ndarray,
        bounds_kji: tuple[int, int, int, int, int, int],
        imp: Implant,
        pts: np.ndarray,
        ijk: np.ndarray,
        q_bounds: tuple[int, int, int, int, int, int],
        error_budget_mm: float,
        surface_step_mm: float = _DEFAULT_SURFACE_STEP_MM,
    ) -> tuple[dict | None, float | None]:
        lo_k, hi_k, lo_j, hi_j, lo_i, hi_i = bounds_kji
        q_k0, q_k1, q_j0, q_j1, q_i0, q_i1 = q_bounds
        if not (
            q_k0 >= lo_k
            and q_k1 < hi_k
            and q_j0 >= lo_j
            and q_j1 < hi_j
            and q_i0 >= lo_i
            and q_i1 < hi_i
        ):
            return None, None

        nk, nj, ni = self._vol.data.shape
        coords = np.vstack((ijk[:, 2] - lo_k, ijk[:, 1] - lo_j, ijk[:, 0] - lo_i))
        d = ndimage.map_coordinates(edt, coords, order=1)

        sx, sy, sz = self._vol.spacing
        gaps: list[float] = []
        if lo_k > 0:
            gaps.append((q_k0 - lo_k + 1) * sz)
        if hi_k < nk:
            gaps.append((hi_k - q_k1) * sz)
        if lo_j > 0:
            gaps.append((q_j0 - lo_j + 1) * sy)
        if hi_j < nj:
            gaps.append((hi_j - q_j1) * sy)
        if lo_i > 0:
            gaps.append((q_i0 - lo_i + 1) * sx)
        if hi_i < ni:
            gaps.append((hi_i - q_i1) * sx)
        min_wall_gap = min(gaps) if gaps else float("inf")
        d_min = float(d.min())
        r_req = d_min + self._cell_diag + 1e-9

        if min_wall_gap <= r_req:
            return None, d_min

        # If any surface point's nearest voxel were in structure (EDT=0), trilinear
        # interpolation over its 8 cell corners (each <= cell_diag) would be <= 0.875*cell_diag.
        if d_min > self._cell_diag:
            surface_hit = False
        else:
            surface_hit = _sample_mask_order0_hit(self._struct_mask, ijk)
        interior_hit = _structure_inside_implant(imp, self._struct_mask, self._vol)
        collision = bool(surface_hit or interior_hit)
        half_voxel = 0.5 * max(self._vol.spacing)  # đại lượng báo cáo (không đổi); phần trừ thật là cận bảo thủ
        bound = conservative_clearance_bound_mm(imp, self._vol.spacing, surface_step_mm)
        measured = 0.0 if collision else max(0.0, float(d_min - bound))
        k = int(np.argmin(d))
        return (
            {
                "type": f"clearance_{self._structure_name}",
                "definition": (
                    "conservative lower bound of min distance implant envelope surface -> structure mask "
                    "(EDT minus ||spacing|| minus surface-sampling bound, LPS mm)"
                ),
                "value_mm": round(measured, 3),
                "collision": collision,
                "interior_overlap": bool(interior_hit),
                "contact_within_discretization": (not collision) and measured < half_voxel,
                "error_budget_mm": error_budget_mm,
                "value_after_budget_mm": round(measured - error_budget_mm, 3),
                "discretization_mm": round(half_voxel, 3),
                "closest_implant_point_lps": [round(float(x), 3) for x in pts[k]],
            },
            d_min,
        )

    def measure(
        self,
        imp: Implant,
        *,
        error_budget_mm: float,
        surface_pts: np.ndarray | None = None,
        ijk_pts: np.ndarray | None = None,
        surface_step_mm: float = _DEFAULT_SURFACE_STEP_MM,
    ) -> dict:
        """Measure clearance and collision for one implant, matching ``clearance_to_structure``.

        ``surface_step_mm`` must be the step used to build ``surface_pts`` (default 0.1 mm, same as
        ``implant_surface_points``): it fixes the surface-sampling term of the conservative bound.
        """
        if self._is_empty:
            raise GeometryError(
                f"{self._structure_name}: mask rỗng — không thể đo, không được báo 'an toàn'"
            )

        pts = implant_surface_points(imp) if surface_pts is None else surface_pts
        ijk = self._vol.lps_to_index(pts) if ijk_pts is None else ijk_pts
        nk, nj, ni = self._vol.data.shape
        shape = np.array([ni, nj, nk])
        if np.any(ijk < 0) or np.any(ijk > shape - 1):
            raise GeometryError("Implant nằm (một phần) ngoài FOV — không đo")

        q_k0 = max(0, int(np.floor(ijk[:, 2].min())))
        q_k1 = min(nk - 1, int(np.ceil(ijk[:, 2].max())))
        q_j0 = max(0, int(np.floor(ijk[:, 1].min())))
        q_j1 = min(nj - 1, int(np.ceil(ijk[:, 1].max())))
        q_i0 = max(0, int(np.floor(ijk[:, 0].min())))
        q_i1 = min(ni - 1, int(np.ceil(ijk[:, 0].max())))
        q_bounds = (q_k0, q_k1, q_j0, q_j1, q_i0, q_i1)

        # 1. Precomputed batch ROI cache (when caller ROI fit within max_edt_voxels).
        if self._sub_edt is not None:
            res, _ = self._try_eval_cached_edt(
                self._sub_edt, self._roi_bounds_kji, imp, pts, ijk, q_bounds, error_budget_mm, surface_step_mm
            )
            if res is not None:
                return res
        # 2. Lazy local certified cache when caller ROI exceeded max_edt_voxels.
        elif self._max_edt_voxels > 0:
            if self._lazy_edt is not None and self._lazy_bounds_kji is not None:
                res, _ = self._try_eval_cached_edt(
                    self._lazy_edt,
                    self._lazy_bounds_kji,
                    imp,
                    pts,
                    ijk,
                    q_bounds,
                    error_budget_mm,
                    surface_step_mm,
                )
                if res is not None:
                    return res

            lazy_cap = min(self._max_edt_voxels, _LAZY_BATCH_EDT_VOXELS)
            bounds = self._cropped_box_around_q(q_bounds, _LAZY_BATCH_MARGIN_MM)
            n_vox = (bounds[1] - bounds[0]) * (bounds[3] - bounds[2]) * (bounds[5] - bounds[4])
            if n_vox > lazy_cap:
                bounds = self._cropped_box_around_q(q_bounds, _EDT_INITIAL_MARGIN_MM)
                n_vox = (bounds[1] - bounds[0]) * (bounds[3] - bounds[2]) * (bounds[5] - bounds[4])

            if n_vox <= lazy_cap:
                lo_k, hi_k, lo_j, hi_j, lo_i, hi_i = bounds
                sub = self._struct_mask[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i]
                if bool(sub.any()):
                    # Release previous lazy cache before allocating a new one.
                    self._lazy_edt = None
                    self._lazy_bounds_kji = None
                    edt = _edt_3d_low_mem(sub, self._vol.spacing)
                    res, d_min = self._try_eval_cached_edt(
                        edt, bounds, imp, pts, ijk, q_bounds, error_budget_mm, surface_step_mm
                    )
                    if res is not None:
                        self._lazy_edt = edt
                        self._lazy_bounds_kji = bounds
                        return res
                    del edt
                    if d_min is not None:
                        r_req = d_min + self._cell_diag + 1e-9
                        bounds2 = self._cropped_box_around_q(q_bounds, r_req)
                        n_vox2 = (
                            (bounds2[1] - bounds2[0])
                            * (bounds2[3] - bounds2[2])
                            * (bounds2[5] - bounds2[4])
                        )
                        if n_vox2 <= lazy_cap:
                            lo2_k, hi2_k, lo2_j, hi2_j, lo2_i, hi2_i = bounds2
                            edt2 = _edt_3d_low_mem(
                                self._struct_mask[lo2_k:hi2_k, lo2_j:hi2_j, lo2_i:hi2_i],
                                self._vol.spacing,
                            )
                            res2, _ = self._try_eval_cached_edt(
                                edt2, bounds2, imp, pts, ijk, q_bounds, error_budget_mm, surface_step_mm
                            )
                            if res2 is not None:
                                self._lazy_edt = edt2
                                self._lazy_bounds_kji = bounds2
                                return res2
                            del edt2

        # 3. Fallback: delegate directly to canonical single-source-of-truth clearance_to_structure.
        return clearance_to_structure(
            imp,
            self._structure_lm,
            self._vol,
            error_budget_mm=error_budget_mm,
            structure_name=self._structure_name,
        )


def surface_containment_ratio(
    bone: LabelMap | np.ndarray,
    vol: Volume,
    imp: Implant,
    *,
    ijk_pts: np.ndarray | None = None,
    mask_affine: np.ndarray | None = None,
) -> float:
    """Fraction in ``[0.0, 1.0]`` of implant envelope surface points inside ``bone``.

    Uses direct nearest-voxel lookup matching ``ndimage.map_coordinates(..., order=0)``
    with zero full-volume or uint8 copy. Raises ``GeometryError`` on invalid mask/affine
    or implant outside volume FOV.
    """
    bone_mask = _unpack_mask(bone, vol, "bone", mask_affine=mask_affine, require_bool=True)
    ijk = vol.lps_to_index(implant_surface_points(imp)) if ijk_pts is None else ijk_pts
    nk, nj, ni = bone_mask.shape
    shape = np.array([ni, nj, nk])
    if np.any(ijk < 0) or np.any(ijk > shape - 1):
        raise GeometryError("Implant nằm (một phần) ngoài FOV — không đo")

    kk = np.clip(np.floor(ijk[:, 2] + 0.5).astype(np.intp), 0, nk - 1)
    jj = np.clip(np.floor(ijk[:, 1] + 0.5).astype(np.intp), 0, nj - 1)
    ii = np.clip(np.floor(ijk[:, 0] + 0.5).astype(np.intp), 0, ni - 1)
    in_bone = bone_mask[kk, jj, ii]
    return float(round(float(np.mean(in_bone)), 6))


__all__ = [
    "BatchClearanceEvaluator",
    "surface_containment_ratio",
]
