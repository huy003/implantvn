"""Batch geometry evaluation helpers for multi-pose implant planning.

Single-source-of-truth accelerator layer living inside ``ivn.geom``:
- ``BatchClearanceEvaluator`` shares one ROI-cropped 3D Euclidean Distance Transform
  per risk structure across a batch of candidate implants, certifying each query
  with the exact wall-gap condition ``min_wall_gap > d.min() + cell_diag + 1e-9``
  (matching ``ivn.geom.geometry._edt_distances_at_points``). Any uncertified query
  or large ROI falls back directly to ``ivn.geom.geometry.clearance_to_structure``.
- ``directional_buccolingual_half_widths`` computes the directional buccal (+bl_dir)
  and lingual (-bl_dir) bone half-widths along the exact same orthogonalized ray and
  sampling grid as ``ivn.geom.geometry.width_profile`` (temporary split helper until
  ``width_profile`` exposes directional walls in A4-03).
- ``surface_containment_ratio`` evaluates the fraction of ``implant_surface_points``
  inside a bone ``LabelMap`` using only the tight implant query bounding box.

Memory & portability guarantees:
- Never allocates full-volume float/uint8 arrays (16 GB RAM safe on 600^3 CBCT).
- Python 3.9+ and NumPy 1.26+ compatible, cross-platform (Windows & macOS).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .dicom_io import Volume
from .geometry import (
    Implant,
    _structure_inside_implant,
    _unpack_mask,
    clearance_to_structure,
    implant_surface_points,
)
from .grid import GeometryError, LabelMap

# ~95 MiB peak for SciPy 3D EDT (~49 B/voxel), keeping batch planning well within 16 GB RAM.
_MAX_BATCH_EDT_VOXELS = 2_000_000


class BatchClearanceEvaluator:
    """ROI-cropped batch EDT accelerator equivalent to ``clearance_to_structure``.

    For every valid implant pose, ``measure(...)`` returns the exact same dictionary
    (bit-identical ``value_mm``, ``value_after_budget_mm``, ``collision``,
    ``interior_overlap``, ``contact_within_discretization``, ``discretization_mm``,
    and ``closest_implant_point_lps``) and raises the exact same ``GeometryError``
    conditions as ``ivn.geom.geometry.clearance_to_structure``.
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
        if isinstance(max_edt_voxels, bool) or not isinstance(max_edt_voxels, (int, np.integer)) or int(max_edt_voxels) < 0:
            raise GeometryError(f"max_edt_voxels phải là số nguyên >= 0, nhận {max_edt_voxels!r}")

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
        self._sub_mask_u8: np.ndarray | None = None
        if not self._is_empty and hi_k > lo_k and hi_j > lo_j and hi_i > lo_i:
            sub = struct_mask[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i]
            if int(sub.size) <= int(max_edt_voxels) and bool(sub.any()):
                self._sub_edt = ndimage.distance_transform_edt(~sub, sampling=(sz, sy, sx))
                self._sub_mask_u8 = sub.astype(np.uint8)

    @property
    def is_empty(self) -> bool:
        """True if the structure mask contains zero foreground voxels."""
        return self._is_empty

    @property
    def uses_batch_edt(self) -> bool:
        """True if the shared ROI-cropped EDT cache is active for this structure."""
        return self._sub_edt is not None

    @property
    def structure_name(self) -> str:
        return self._structure_name

    def measure(
        self,
        imp: Implant,
        *,
        error_budget_mm: float,
        surface_pts: np.ndarray | None = None,
        ijk_pts: np.ndarray | None = None,
    ) -> dict:
        """Measure clearance and collision for one implant, matching ``clearance_to_structure``."""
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

        lo_k, hi_k, lo_j, hi_j, lo_i, hi_i = self._roi_bounds_kji
        if (
            self._sub_edt is not None
            and self._sub_mask_u8 is not None
            and q_k0 >= lo_k
            and q_k1 < hi_k
            and q_j0 >= lo_j
            and q_j1 < hi_j
            and q_i0 >= lo_i
            and q_i1 < hi_i
        ):
            coords = np.vstack((ijk[:, 2] - lo_k, ijk[:, 1] - lo_j, ijk[:, 0] - lo_i))
            d = ndimage.map_coordinates(self._sub_edt, coords, order=1)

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

            if min_wall_gap > r_req:
                # If any surface point's nearest voxel were in structure (EDT=0), trilinear
                # interpolation over its 8 cell corners (each <= cell_diag) would be <= 0.875*cell_diag.
                if d_min > self._cell_diag:
                    surface_hit = False
                else:
                    surface_hit = bool(
                        ndimage.map_coordinates(self._sub_mask_u8, coords, order=0).any()
                    )
                interior_hit = _structure_inside_implant(imp, self._struct_mask, self._vol)
                collision = bool(surface_hit or interior_hit)
                half_voxel = 0.5 * max(self._vol.spacing)
                measured = 0.0 if collision else max(0.0, float(d_min - half_voxel))
                k = int(np.argmin(d))
                return {
                    "type": f"clearance_{self._structure_name}",
                    "definition": "min distance implant envelope surface -> structure mask surface (EDT, LPS mm)",
                    "value_mm": round(measured, 3),
                    "collision": collision,
                    "interior_overlap": bool(interior_hit),
                    "contact_within_discretization": (not collision) and measured < half_voxel,
                    "error_budget_mm": error_budget_mm,
                    "value_after_budget_mm": round(measured - error_budget_mm, 3),
                    "discretization_mm": round(half_voxel, 3),
                    "closest_implant_point_lps": [round(float(x), 3) for x in pts[k]],
                }

        # Fallback: delegate directly to canonical single-source-of-truth clearance_to_structure.
        return clearance_to_structure(
            imp,
            self._structure_lm,
            self._vol,
            error_budget_mm=error_budget_mm,
            structure_name=self._structure_name,
        )


def directional_buccolingual_half_widths(
    bone: LabelMap | np.ndarray,
    vol: Volume,
    imp: Implant,
    bl_dir_lps,
    depths_mm,
    *,
    step_mm: float = 0.05,
    max_half_mm: float = 15.0,
    mask_affine: np.ndarray | None = None,
) -> tuple[float, float] | None:
    """Measure minimum directional bone half-widths along ``+bl_dir`` (buccal) and ``-bl_dir`` (lingual).

    Uses the exact same orthogonalized ``bl_dir_lps`` ray, sampling grid, and boundary
    rules as ``ivn.geom.geometry.width_profile``. Intended strictly for the directional
    buccal/lingual wall split while ``width_profile`` / ``width_deficit`` remain the
    sole source of truth for ridge width and width deficit.

    Returns ``(min_buccal_half_mm, min_lingual_half_mm)`` measured from the implant axis,
    or ``None`` (fail closed) if the implant axis exits ``bone`` at any sampled depth.
    """
    bone_mask = _unpack_mask(bone, vol, "bone", mask_affine=mask_affine, require_bool=True)
    bl = np.asarray(bl_dir_lps, float)
    bl = bl - np.dot(bl, imp.axis) * imp.axis
    norm_bl = float(np.linalg.norm(bl))
    if not np.isfinite(norm_bl) or norm_bl <= 1e-9:
        raise GeometryError("bl_dir_lps không hợp lệ hoặc song song trục implant")
    bl /= norm_bl

    depths_arr = np.asarray(list(depths_mm), dtype=np.float64)
    if depths_arr.size == 0:
        return None

    nk, nj, ni = bone_mask.shape
    ts = np.arange(-max_half_mm, max_half_mm + step_mm / 2, step_mm)
    n_ts = len(ts)
    mid = n_ts // 2

    entry = np.array(imp.entry_lps, dtype=np.float64)
    centers = entry[None, :] + depths_arr[:, None] * imp.axis[None, :]
    pts_all = (centers[:, None, :] + ts[None, :, None] * bl[None, None, :]).reshape(-1, 3)
    ijk_all = vol.lps_to_index(pts_all).reshape(depths_arr.size, n_ts, 3)

    buccal_halves: list[float] = []
    lingual_halves: list[float] = []

    for d_idx in range(depths_arr.size):
        ijk = ijk_all[d_idx]
        kc, jc, ic = ijk[:, 2], ijk[:, 1], ijk[:, 0]
        inb = (kc >= 0) & (kc <= nk - 1) & (jc >= 0) & (jc <= nj - 1) & (ic >= 0) & (ic <= ni - 1)
        vals = np.zeros(n_ts, dtype=bool)
        if inb.any():
            kk = np.floor(kc[inb] + 0.5).astype(np.intp)
            jj = np.floor(jc[inb] + 0.5).astype(np.intp)
            ii = np.floor(ic[inb] + 0.5).astype(np.intp)
            vals[inb] = bone_mask[kk, jj, ii]
        if not vals[mid]:
            return None
        lo = mid
        while lo > 0 and vals[lo - 1]:
            lo -= 1
        hi = mid
        while hi < n_ts - 1 and vals[hi + 1]:
            hi += 1
        if lo == 0 or hi == n_ts - 1:
            raise GeometryError("Đường đo chạm biên — tăng max_half_mm hoặc kiểm tra mask")
        buccal_halves.append(float((hi - mid + 0.5) * step_mm))
        lingual_halves.append(float((mid - lo + 0.5) * step_mm))

    return float(min(buccal_halves)), float(min(lingual_halves))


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

    kk = np.floor(ijk[:, 2] + 0.5).astype(np.intp)
    jj = np.floor(ijk[:, 1] + 0.5).astype(np.intp)
    ii = np.floor(ijk[:, 0] + 0.5).astype(np.intp)
    in_bone = bone_mask[kk, jj, ii]
    return float(round(float(np.mean(in_bone)), 6))


__all__ = [
    "BatchClearanceEvaluator",
    "directional_buccolingual_half_widths",
    "surface_containment_ratio",
]
