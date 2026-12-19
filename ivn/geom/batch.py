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

import hashlib
import math
import threading
import weakref

import numpy as np
from scipy import ndimage

from .dicom_io import Volume
from .geometry import (
    _DEFAULT_SURFACE_STEP_MM,
    _EDT_INITIAL_MARGIN_MM,
    Implant,
    _TruncatedSinusMask,
    _edt_3d_low_mem,
    _index_to_lps_affine,
    _lps_to_index_affine,
    _sample_mask_order0_hit,
    _slab_step,
    _structure_inside_implant,
    _take_exact_items,
    _touches_fov,
    _unpack_mask,
    _validate_implant,
    _validate_int_vec3,
    _validate_non_negative_float,
    _validate_positive_float,
    _validate_volume_grid,
    clearance_to_structure,
    conservative_clearance_bound_mm,
    implant_surface_points,
)
from .grid import _EXACT_INT_TYPES, GeometryError, LabelMap, assert_affine_matches, validate_voxel_affine

# ~39 MiB peak with _edt_3d_low_mem (~20 B/voxel), well below 1/4 of 400^3 float32 (~61 MiB).
_MAX_BATCH_EDT_VOXELS = 2_000_000
# ~11.8 MiB peak (~4.6 MiB retained) for lazy per-site crop when caller ROI exceeds budget.
_LAZY_BATCH_EDT_VOXELS = 600_000
_LAZY_BATCH_MARGIN_MM = 8.0
_REAL_SAMPLE_DTYPE_KINDS = ("f", "i", "u")
_SAMPLE_BIND_ATOL = 1e-4
_ALL_ONES_U64 = 0x0101010101010101
_HIGH_BITS_U64 = 0xFEFEFEFEFEFEFEFE
_STATE_HASH_CHUNK_ELEMS = 65_536
_MAX_IMMUTABLE_CACHE_ENTRIES = 64
_CACHE_LOCK = threading.RLock()
_ArrayCacheMeta = tuple[tuple[int, ...], tuple[int, ...], str, int]
_DigestCacheEntry = tuple[weakref.ReferenceType[np.ndarray], _ArrayCacheMeta, bytes]
_IMMUTABLE_RAW_SHA256_CACHE: dict[int, _DigestCacheEntry] = {}
_IMMUTABLE_STATE_DIGEST_CACHE: dict[int, _DigestCacheEntry] = {}


def _is_strictly_immutable_array(arr: object) -> bool:
    """True only when ``arr`` and its entire ``.base`` chain are un-toggleably read-only ``bytes``-backed."""
    cur: object = arr
    seen: set[int] = set()
    while True:
        if type(cur) is not np.ndarray and type(cur) is not _TruncatedSinusMask:
            return False
        obj_id = id(cur)
        if obj_id in seen:
            return False
        seen.add(obj_id)
        if cur.dtype.hasobject or cur.flags.writeable or cur.flags.writebackifcopy:
            return False
        base = cur.base
        if base is None:
            # owndata=True arrays allow setflags(write=True) -> mutate -> setflags(write=False).
            return False
        if type(base) is bytes:
            return True
        if type(base) is np.ndarray or type(base) is _TruncatedSinusMask:
            cur = base
            continue
        return False


def _dtype_signature(dt: np.dtype) -> str:
    """Canonical dtype signature avoiding ``|V*`` collisions across structured/subarray dtypes."""
    if dt.names is not None or dt.subdtype is not None:
        return f"{dt.str}:{repr(dt)}"
    return dt.str


def _array_cache_meta(arr: np.ndarray) -> _ArrayCacheMeta:
    return (arr.shape, arr.strides, _dtype_signature(arr.dtype), int(arr.ctypes.data))


def _immutable_snapshot(mask: object) -> tuple[np.ndarray, _ArrayCacheMeta] | None:
    """Return a thread-local zero-copy ndarray header and metadata for strictly immutable arrays."""
    if (
        type(mask) is np.ndarray or type(mask) is _TruncatedSinusMask
    ) and _is_strictly_immutable_array(mask):
        snap = mask.view(np.ndarray)
        if _is_strictly_immutable_array(snap):
            return snap, _array_cache_meta(snap)
    return None


def _lookup_immutable_cache(
    cache: dict[int, _DigestCacheEntry],
    arr: np.ndarray,
    meta: _ArrayCacheMeta,
) -> bytes | None:
    key = id(arr)
    with _CACHE_LOCK:
        entry = cache.get(key)
        if entry is None:
            return None
        ref, cached_meta, digest = entry
        if ref() is arr and cached_meta == meta:
            return digest
        return None


def _store_immutable_cache(
    cache: dict[int, _DigestCacheEntry],
    arr: np.ndarray,
    meta: _ArrayCacheMeta,
    digest: bytes,
) -> None:
    key = id(arr)
    lock = _CACHE_LOCK

    def _evict(dead_ref: weakref.ReferenceType[np.ndarray]) -> None:
        with lock:
            entry = cache.get(key)
            if entry is not None and entry[0] is dead_ref:
                del cache[key]

    try:
        ref = weakref.ref(arr, _evict)
    except TypeError:
        return
    with _CACHE_LOCK:
        if len(cache) >= _MAX_IMMUTABLE_CACHE_ENTRIES and key not in cache:
            dead_keys = [k for k, v in cache.items() if v[0]() is None]
            for dk in dead_keys:
                cache.pop(dk, None)
            if len(cache) >= _MAX_IMMUTABLE_CACHE_ENTRIES:
                cache.pop(next(iter(cache)), None)
        cache[key] = (ref, meta, digest)


def _flush_state_runs(h: object, runs: list[int]) -> None:
    if runs[0]:
        h.update(b"\x00" + runs[0].to_bytes(8, "little"))  # type: ignore[attr-defined]
        runs[0] = 0
    elif runs[1]:
        h.update(b"\x01" + runs[1].to_bytes(8, "little"))  # type: ignore[attr-defined]
        runs[1] = 0


def _feed_u8_chunks(h: object, c_u8: np.ndarray, runs: list[int], *, flush_tail: bool) -> None:
    """Feed a 1D C-contiguous uint8 buffer via a strictly bijective run+bitpack encoding."""
    n = int(c_u8.size)
    for start in range(0, n, _STATE_HASH_CHUNK_ELEMS):
        end = min(n, start + _STATE_HASH_CHUNK_ELEMS)
        chunk = c_u8[start:end]
        ln = end - start
        n8 = (ln // 8) * 8
        tail_empty = n8 == ln
        ov = int(np.bitwise_or.reduce(chunk[:n8].view(np.uint64))) if n8 else 0
        if ov == 0 and (tail_empty or not bool(chunk[n8:].any())):
            if runs[1]:
                h.update(b"\x01" + runs[1].to_bytes(8, "little"))  # type: ignore[attr-defined]
                runs[1] = 0
            runs[0] += ln
            continue
        if ov == _ALL_ONES_U64 or n8 == 0:
            av = int(np.bitwise_and.reduce(chunk[:n8].view(np.uint64))) if n8 else _ALL_ONES_U64
            if av == _ALL_ONES_U64 and (
                tail_empty or (int(chunk[n8:].min()) == 1 and int(chunk[n8:].max()) == 1)
            ):
                if runs[0]:
                    h.update(b"\x00" + runs[0].to_bytes(8, "little"))  # type: ignore[attr-defined]
                    runs[0] = 0
                runs[1] += ln
                continue
        _flush_state_runs(h, runs)
        if (ov & _HIGH_BITS_U64) == 0 and (tail_empty or int(chunk[n8:].max()) <= 1):
            h.update(b"\x02" + ln.to_bytes(4, "little"))  # type: ignore[attr-defined]
            h.update(memoryview(np.packbits(chunk)))  # type: ignore[attr-defined]
        else:
            h.update(b"\x03" + ln.to_bytes(4, "little"))  # type: ignore[attr-defined]
            h.update(memoryview(chunk))  # type: ignore[attr-defined]
    if flush_tail:
        _flush_state_runs(h, runs)


def _feed_contig_u8_bijective(
    h: object,
    c_u8: np.ndarray,
    runs: list[int],
    *,
    pending: list[np.ndarray] | None = None,
    flush: bool = True,
) -> None:
    """Feed a 1D C-contiguous uint8/bool buffer, optionally aligning chunks across slabs."""
    if pending is None:
        _feed_u8_chunks(h, c_u8, runs, flush_tail=flush)
        return
    if pending:
        prev = pending.pop()
        need = _STATE_HASH_CHUNK_ELEMS - int(prev.size)
        if int(c_u8.size) < need:
            combined = np.concatenate((prev, c_u8))
            if flush:
                _feed_u8_chunks(h, combined, runs, flush_tail=True)
            else:
                pending.append(combined)
            return
        full_chunk = np.concatenate((prev, c_u8[:need]))
        _feed_u8_chunks(h, full_chunk, runs, flush_tail=False)
        c_u8 = c_u8[need:]
    n_rem = int(c_u8.size)
    if n_rem == 0:
        if flush:
            _flush_state_runs(h, runs)
        return
    if flush:
        _feed_u8_chunks(h, c_u8, runs, flush_tail=True)
        return
    n_full = (n_rem // _STATE_HASH_CHUNK_ELEMS) * _STATE_HASH_CHUNK_ELEMS
    if n_full > 0:
        _feed_u8_chunks(h, c_u8[:n_full], runs, flush_tail=False)
    if n_full < n_rem:
        pending.append(c_u8[n_full:].copy())


def _mask_state_digest(mask: np.ndarray) -> bytes:
    """Bijective SHA-256 state signature over KJI mask bytes without full-volume copies.

    - Strictly immutable ``bytes``-backed arrays (verified down the entire ``.base`` chain)
      reuse their cached digest for the object's lifetime, evicted on weakref GC.
    - Hashing and metadata capture operate on a thread-local zero-copy view snapshot so
      concurrent ``shape``/``strides``/``dtype`` ABA flips cannot poison the cache.
    - Writeable (or non-``bytes``-backed) arrays are always re-verified over every byte
      using 64 KiB L1/L2-friendly run+bitpack SHA-256 chunks (~6-21x faster than raw
      SHA-256 on 136 MB CBCT masks in Python 3.9 OpenSSL while remaining 1-to-1 invertible
      over every raw byte including non-canonical ``>= 2`` bytes viewed as ``bool``).
    """
    cache_meta: _ArrayCacheMeta | None = None
    snap_info = _immutable_snapshot(mask)
    if snap_info is not None:
        snap, cache_meta = snap_info
        cached = _lookup_immutable_cache(_IMMUTABLE_STATE_DIGEST_CACHE, mask, cache_meta)
        if cached is not None:
            return cached
        plain = snap
    else:
        plain = np.asarray(mask)

    dtype_bytes = _dtype_signature(plain.dtype).encode("utf-8")
    h = hashlib.sha256()
    h.update(b"ivn-mask-state-v1:")
    h.update(len(plain.shape).to_bytes(4, "little"))
    for dim in plain.shape:
        h.update(int(dim).to_bytes(8, "little"))
    h.update(len(dtype_bytes).to_bytes(4, "little"))
    h.update(dtype_bytes)

    if plain.size > 0:
        if plain.dtype.itemsize == 1:
            runs = [0, 0]
            if plain.flags.c_contiguous:
                _feed_contig_u8_bijective(h, plain.reshape(-1).view(np.uint8), runs, flush=True)
            elif plain.ndim == 3:
                nk, nj, ni = plain.shape
                step_k = _slab_step(nk, nj, ni)
                pending: list[np.ndarray] = []
                for ks in range(0, nk, step_k):
                    ke = min(nk, ks + step_k)
                    slab = np.ascontiguousarray(plain[ks:ke])
                    _feed_contig_u8_bijective(
                        h,
                        slab.reshape(-1).view(np.uint8),
                        runs,
                        pending=pending,
                        flush=(ke == nk),
                    )
            else:
                slab = np.ascontiguousarray(plain)
                _feed_contig_u8_bijective(h, slab.reshape(-1).view(np.uint8), runs, flush=True)
        else:
            h.update(b"\x04")
            if plain.flags.c_contiguous:
                h.update(memoryview(plain).cast("B"))
            elif plain.ndim == 3:
                nk, nj, ni = plain.shape
                step_k = _slab_step(nk, nj, ni)
                for ks in range(0, nk, step_k):
                    slab = np.ascontiguousarray(plain[ks : min(nk, ks + step_k)])
                    h.update(memoryview(slab).cast("B"))
            else:
                h.update(memoryview(np.ascontiguousarray(plain)).cast("B"))

    digest = h.digest()
    if cache_meta is not None and _is_strictly_immutable_array(mask):
        _store_immutable_cache(_IMMUTABLE_STATE_DIGEST_CACHE, mask, cache_meta, digest)
    return digest


def _mask_sha256_digest(mask: np.ndarray) -> bytes:
    """Tính chữ ký SHA-256 theo thứ tự KJI trên mảng bool không cấp phát toàn volume."""
    cache_meta: _ArrayCacheMeta | None = None
    snap_info = _immutable_snapshot(mask)
    if snap_info is not None:
        snap, cache_meta = snap_info
        cached = _lookup_immutable_cache(_IMMUTABLE_RAW_SHA256_CACHE, mask, cache_meta)
        if cached is not None:
            return cached
        plain = snap
    else:
        plain = np.asarray(mask)

    h = hashlib.sha256()
    if plain.size == 0:
        digest = h.digest()
    elif plain.flags.c_contiguous:
        h.update(memoryview(plain).cast("B"))
        digest = h.digest()
    elif plain.ndim == 3:
        nk, nj, ni = plain.shape
        step_k = _slab_step(nk, nj, ni)
        for ks in range(0, nk, step_k):
            slab = np.ascontiguousarray(plain[ks : min(nk, ks + step_k)])
            h.update(memoryview(slab).cast("B"))
        digest = h.digest()
    else:
        h.update(memoryview(np.ascontiguousarray(plain)).cast("B"))
        digest = h.digest()

    if cache_meta is not None and _is_strictly_immutable_array(mask):
        _store_immutable_cache(_IMMUTABLE_RAW_SHA256_CACHE, mask, cache_meta, digest)
    return digest


def _validate_real_points_3d(arr: object, label: str) -> np.ndarray:
    """Xác thực ndarray số thực hữu hạn (không bool/complex/object/chuỗi) có shape (N, 3), N >= 1."""
    if (
        not isinstance(arr, np.ndarray)
        or arr.dtype.kind not in _REAL_SAMPLE_DTYPE_KINDS
        or arr.ndim != 2
        or arr.shape[0] == 0
        or arr.shape[1] != 3
        or not bool(np.all(np.isfinite(arr)))
    ):
        raise GeometryError(f"{label}: phải là ndarray số thực hữu hạn shape (N, 3)")
    return arr


def _match_canonical_surface_ijk(
    imp: Implant,
    vol_aff: np.ndarray,
    ijk_in: np.ndarray,
) -> np.ndarray:
    """Xác thực ijk_in khớp trọn vẹn lưới implant_surface_points(imp, step_mm=...) dưới vol_aff."""
    e, _a, axis, length, diameter = _validate_implant(imp)
    r = diameter / 2.0
    n_total = int(ijk_in.shape[0])
    if n_total < 144:
        raise GeometryError("ijk_pts: số điểm không khớp lưới implant_surface_points")

    def_pts = implant_surface_points(imp, step_mm=_DEFAULT_SURFACE_STEP_MM)
    def_ijk = _lps_to_index_affine(vol_aff, def_pts)
    if ijk_in.shape == def_ijk.shape and bool(
        np.allclose(ijk_in, def_ijk, rtol=0.0, atol=_SAMPLE_BIND_ATOL)
    ):
        return def_ijk

    pts_lps = _index_to_lps_affine(vol_aff, ijk_in)
    t = (pts_lps - e) @ axis
    non_zero = np.flatnonzero(np.abs(t) > max(1e-6, 1e-6 * length))
    if non_zero.size == 0:
        raise GeometryError("ijk_pts: không khớp cấu trúc lưới implant_surface_points")
    n_ang = int(non_zero[0])
    if n_ang < 24 or n_total % n_ang != 0:
        raise GeometryError("ijk_pts: số điểm vòng không khớp implant_surface_points")
    t1 = float(t[n_ang])
    if t1 <= 0.0:
        raise GeometryError("ijk_pts: bước dọc trục không khớp implant_surface_points")
    n_len = int(round(length / t1)) + 1
    rem = (n_total // n_ang) - n_len
    if n_len < 2 or rem < 4 or rem % 2 != 0:
        raise GeometryError("ijk_pts: số điểm nắp không khớp implant_surface_points")
    n_rad = rem // 2

    lo_candidates: list[float] = []
    hi_candidates: list[float] = []
    if n_ang > 24:
        hi_candidates.append((2.0 * math.pi * r) / n_ang)
        lo_candidates.append((2.0 * math.pi * r) / (n_ang + 1))
    else:
        lo_candidates.append((2.0 * math.pi * r) / 25.0)
    if n_len > 2:
        hi_candidates.append(length / (n_len - 1))
        lo_candidates.append(length / n_len)
    else:
        lo_candidates.append(length / 2.0)
    if n_rad > 2:
        hi_candidates.append(r / (n_rad - 1))
        lo_candidates.append(r / n_rad)
    else:
        lo_candidates.append(r / 2.0)
    lo_s = max(lo_candidates)
    hi_s = min(hi_candidates) if hi_candidates else lo_s * 2.0
    if hi_s >= lo_s * (1.0 - 1e-9):
        for st in (0.5 * (lo_s + hi_s), lo_s * (1.0 + 1e-12), hi_s * (1.0 - 1e-12), lo_s, hi_s):
            if (
                st > 0.0
                and max(24, int(2.0 * np.pi * r / st)) == n_ang
                and max(2, int(length / st) + 1) == n_len
                and max(2, int(r / st) + 1) == n_rad
            ):
                exp_pts = implant_surface_points(imp, step_mm=st)
                exp_ijk = _lps_to_index_affine(vol_aff, exp_pts)
                if ijk_in.shape == exp_ijk.shape and bool(
                    np.allclose(ijk_in, exp_ijk, rtol=0.0, atol=_SAMPLE_BIND_ATOL)
                ):
                    return exp_ijk
    raise GeometryError("ijk_pts: không khớp phép chiếu affine của implant_surface_points")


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
            type(max_edt_voxels) not in _EXACT_INT_TYPES
            or int(max_edt_voxels) < 0
        ):
            raise GeometryError(
                f"max_edt_voxels phải là số nguyên >= 0, nhận {max_edt_voxels!r}"
            )
        if not isinstance(structure_name, str) or not structure_name.strip():
            raise GeometryError("structure_name: phải là chuỗi không rỗng")

        init_vol_aff, init_vol_sp = _validate_volume_grid(vol, "vol")
        struct_mask = _unpack_mask(
            structure, vol, structure_name, mask_affine=mask_affine, require_bool=True
        )
        init_vol_aff_snap = init_vol_aff.copy()
        init_vol_aff_snap.setflags(write=False)

        if isinstance(structure, LabelMap):
            raw_mask_source: LabelMap | None = structure
            raw_mask_affine_source: object = None
            init_mask_aff = validate_voxel_affine(
                structure.affine, name=f"{structure_name}.affine"
            )
        else:
            raw_mask_source = None
            raw_mask_affine_source = mask_affine
            init_mask_aff = validate_voxel_affine(
                mask_affine, name=f"{structure_name}.affine"
            )
        init_mask_aff_snap = init_mask_aff.copy()
        init_mask_aff_snap.setflags(write=False)

        raw_mask_array = structure.data if isinstance(structure, LabelMap) else structure
        self._init_vol_affine: np.ndarray = init_vol_aff_snap
        self._init_vol_spacing: tuple[float, float, float] = init_vol_sp
        self._init_vol_shape: tuple[int, int, int] = (
            int(vol.data.shape[0]),
            int(vol.data.shape[1]),
            int(vol.data.shape[2]),
        )
        self._init_mask_affine: np.ndarray = init_mask_aff_snap
        self._raw_mask_source: LabelMap | None = raw_mask_source
        self._raw_mask_affine_source: object = raw_mask_affine_source
        self._raw_mask_array: np.ndarray = raw_mask_array
        self._mask_digest: bytes = _mask_state_digest(raw_mask_array)
        self._structure_lm: LabelMap = (
            structure if isinstance(structure, LabelMap) else LabelMap(raw_mask_array, init_mask_aff_snap)
        )
        self._struct_mask: np.ndarray = struct_mask
        self._vol: Volume = vol
        self._structure_name: str = structure_name
        self._is_empty: bool = not bool(struct_mask.any())
        self._max_edt_voxels: int = int(max_edt_voxels)

        nk, nj, ni = struct_mask.shape
        roi_pair = _take_exact_items(roi_bbox_ijk, 2, "roi_bbox_ijk")
        raw_lo_i, raw_lo_j, raw_lo_k = _validate_int_vec3(roi_pair[0], "roi_bbox_ijk[0]")
        raw_hi_i, raw_hi_j, raw_hi_k = _validate_int_vec3(roi_pair[1], "roi_bbox_ijk[1]")
        lo_i = max(0, min(ni, raw_lo_i))
        lo_j = max(0, min(nj, raw_lo_j))
        lo_k = max(0, min(nk, raw_lo_k))
        hi_i = max(lo_i, min(ni, raw_hi_i))
        hi_j = max(lo_j, min(nj, raw_hi_j))
        hi_k = max(lo_k, min(nk, raw_hi_k))
        self._roi_bounds_kji: tuple[int, int, int, int, int, int] = (
            lo_k,
            hi_k,
            lo_j,
            hi_j,
            lo_i,
            hi_i,
        )

        sx, sy, sz = init_vol_sp
        self._cell_diag: float = math.sqrt(sx * sx + sy * sy + sz * sz)

        self._sub_edt: np.ndarray | None = None
        self._lazy_edt: np.ndarray | None = None
        self._lazy_bounds_kji: tuple[int, int, int, int, int, int] | None = None
        self._rebuild_precomputed_edt()

    def _rebuild_precomputed_edt(self) -> None:
        self._sub_edt = None
        lo_k, hi_k, lo_j, hi_j, lo_i, hi_i = self._roi_bounds_kji
        if not self._is_empty and hi_k > lo_k and hi_j > lo_j and hi_i > lo_i:
            sub = self._struct_mask[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i]
            if int(sub.size) <= self._max_edt_voxels and bool(sub.any()):
                self._sub_edt = _edt_3d_low_mem(sub, self._init_vol_spacing)

    def _refresh_mask_cache_if_edited(self) -> None:
        raw_arr = self._raw_mask_array
        if self._raw_mask_source is not None and (
            not isinstance(self._raw_mask_source, LabelMap)
            or self._raw_mask_source.data is not raw_arr
        ):
            raise GeometryError(f"{self._structure_name}: mảng mask đã bị thay thế sau khi khởi tạo")
        if (
            not isinstance(raw_arr, np.ndarray)
            or raw_arr.shape != self._init_vol_shape
            or raw_arr.dtype != np.dtype(bool)
        ):
            raise GeometryError(f"{self._structure_name}: dữ liệu mask không hợp lệ")
        live_digest = _mask_state_digest(raw_arr)
        if live_digest == self._mask_digest:
            return
        self._mask_digest = live_digest
        self._sub_edt = None
        self._lazy_edt = None
        self._lazy_bounds_kji = None
        is_empty = not bool(raw_arr.any())
        self._is_empty = is_empty
        if "sinus" in self._structure_name.casefold() and not is_empty and _touches_fov(raw_arr, self._vol):
            self._struct_mask = raw_arr.view(_TruncatedSinusMask)
        else:
            self._struct_mask = raw_arr
        self._rebuild_precomputed_edt()

    @property
    def is_empty(self) -> bool:
        """True if the structure mask contains zero foreground voxels."""
        self._refresh_mask_cache_if_edited()
        return self._is_empty

    @property
    def uses_batch_edt(self) -> bool:
        """True if an ROI-cropped EDT cache (precomputed or lazy) is active."""
        self._refresh_mask_cache_if_edited()
        return (self._sub_edt is not None) or (self._lazy_edt is not None)

    @property
    def structure_name(self) -> str:
        return self._structure_name

    def _revalidate_live_grid(self) -> tuple[np.ndarray, tuple[float, float, float]]:
        """Xác thực lại lưới live của volume và mask khớp tuyệt đối bản chụp lúc khởi tạo."""
        live_vol_aff, live_vol_sp = _validate_volume_grid(self._vol, "vol")
        live_shape = (
            int(self._vol.data.shape[0]),
            int(self._vol.data.shape[1]),
            int(self._vol.data.shape[2]),
        )
        if live_shape != self._init_vol_shape:
            raise GeometryError(
                f"BatchClearanceEvaluator: shape volume {live_shape} đã thay đổi so với lúc khởi tạo {self._init_vol_shape}"
            )
        if live_vol_sp != self._init_vol_spacing:
            raise GeometryError(
                f"BatchClearanceEvaluator: vol.spacing {live_vol_sp} đã thay đổi so với lúc khởi tạo {self._init_vol_spacing}"
            )
        if not np.array_equal(live_vol_aff, self._init_vol_affine):
            raise GeometryError(
                "BatchClearanceEvaluator: vol.affine đã bị thay đổi sau khi khởi tạo cache EDT"
            )

        if self._raw_mask_source is not None:
            if not isinstance(self._raw_mask_source, LabelMap):
                raise GeometryError(f"{self._structure_name}: LabelMap không hợp lệ")
            if (
                not isinstance(self._raw_mask_source.data, np.ndarray)
                or self._raw_mask_source.data.shape != self._init_vol_shape
                or self._raw_mask_source.data.dtype != np.dtype(bool)
            ):
                raise GeometryError(f"{self._structure_name}: dữ liệu mask đã thay đổi không hợp lệ")
            if self._raw_mask_source.data is not self._raw_mask_array:
                raise GeometryError(f"{self._structure_name}: mảng mask đã bị thay thế sau khi khởi tạo")
            live_mask_aff = validate_voxel_affine(
                self._raw_mask_source.affine, name=f"{self._structure_name}.affine"
            )
        else:
            if (
                not isinstance(self._raw_mask_array, np.ndarray)
                or self._raw_mask_array.shape != self._init_vol_shape
                or self._raw_mask_array.dtype != np.dtype(bool)
            ):
                raise GeometryError(f"{self._structure_name}: dữ liệu mask không hợp lệ")
            live_mask_aff = validate_voxel_affine(
                self._raw_mask_affine_source, name=f"{self._structure_name}.affine"
            )

        if not np.array_equal(live_mask_aff, self._init_mask_affine):
            raise GeometryError(
                f"{self._structure_name}: affine của mask đã bị thay đổi sau khi khởi tạo cache EDT"
            )
        assert_affine_matches(live_mask_aff, live_vol_aff, self._structure_name)
        self._refresh_mask_cache_if_edited()
        return live_vol_aff, live_vol_sp

    def _cropped_box_around_q(
        self,
        q_bounds: tuple[int, int, int, int, int, int],
        margin_mm: float,
    ) -> tuple[int, int, int, int, int, int]:
        q_k0, q_k1, q_j0, q_j1, q_i0, q_i1 = q_bounds
        nk, nj, ni = self._init_vol_shape
        sx, sy, sz = self._init_vol_spacing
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

        nk, nj, ni = self._init_vol_shape
        coords = np.vstack((ijk[:, 2] - lo_k, ijk[:, 1] - lo_j, ijk[:, 0] - lo_i))
        d = ndimage.map_coordinates(edt, coords, order=1)

        sx, sy, sz = self._init_vol_spacing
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
        interior_hit = _structure_inside_implant(
            imp, self._struct_mask, self._vol, aff=self._init_vol_affine
        )
        collision = bool(surface_hit or interior_hit)
        half_voxel = 0.5 * max(self._init_vol_spacing)  # đại lượng báo cáo (không đổi); phần trừ thật là cận bảo thủ
        bound = conservative_clearance_bound_mm(imp, self._init_vol_spacing, surface_step_mm)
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
        live_vol_aff, _ = self._revalidate_live_grid()
        _validate_implant(imp)
        budget = _validate_non_negative_float(error_budget_mm, "error_budget_mm")
        step = _validate_positive_float(surface_step_mm, "surface_step_mm")

        if surface_pts is not None:
            _validate_real_points_3d(surface_pts, "surface_pts")
        if ijk_pts is not None:
            _validate_real_points_3d(ijk_pts, "ijk_pts")

        if self._is_empty:
            raise GeometryError(
                f"{self._structure_name}: mask rỗng — không thể đo, không được báo 'an toàn'"
            )

        expected_pts = implant_surface_points(imp, step_mm=step)
        expected_ijk = _lps_to_index_affine(live_vol_aff, expected_pts)
        if surface_pts is not None and (
            surface_pts.shape != expected_pts.shape
            or not bool(np.allclose(surface_pts, expected_pts, rtol=0.0, atol=_SAMPLE_BIND_ATOL))
        ):
            raise GeometryError(
                "surface_pts: không khớp hình học implant pose và surface_step_mm đã yêu cầu"
            )
        if ijk_pts is not None and (
            ijk_pts.shape != expected_ijk.shape
            or not bool(np.allclose(ijk_pts, expected_ijk, rtol=0.0, atol=_SAMPLE_BIND_ATOL))
        ):
            raise GeometryError(
                "ijk_pts: không khớp phép chiếu affine của implant pose và surface_step_mm"
            )
        pts = expected_pts
        ijk = expected_ijk

        nk, nj, ni = self._init_vol_shape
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
                self._sub_edt, self._roi_bounds_kji, imp, pts, ijk, q_bounds, budget, step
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
                    budget,
                    step,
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
                    edt = _edt_3d_low_mem(sub, self._init_vol_spacing)
                    res, d_min = self._try_eval_cached_edt(
                        edt, bounds, imp, pts, ijk, q_bounds, budget, step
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
                                self._init_vol_spacing,
                            )
                            res2, _ = self._try_eval_cached_edt(
                                edt2, bounds2, imp, pts, ijk, q_bounds, budget, step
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
            error_budget_mm=budget,
            structure_name=self._structure_name,
            surface_step_mm=step,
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
    _validate_implant(imp)
    vol_aff, _ = _validate_volume_grid(vol, "vol")
    bone_mask = _unpack_mask(bone, vol, "bone", mask_affine=mask_affine, require_bool=True)
    if ijk_pts is None:
        ijk = _lps_to_index_affine(vol_aff, implant_surface_points(imp))
    else:
        valid_ijk = _validate_real_points_3d(ijk_pts, "ijk_pts")
        ijk = _match_canonical_surface_ijk(imp, vol_aff, np.asarray(valid_ijk, dtype=np.float64))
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
