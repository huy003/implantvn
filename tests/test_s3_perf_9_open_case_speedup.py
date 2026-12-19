"""S3-PERF-9: bit-exact STL dedup, fast legacy segmentation load, fail-closed guards, and speedup tests.

Covers:
1. ``ivn.mesh_io._deduplicate_stl_vertices`` (float32 binary STL & float64 ASCII STL) bit-exact
   parity with ``np.unique(clean, axis=0, return_inverse=True)`` including -0.0, subnormals,
   extremes, embedded/trailing zero bytes, degenerate retention/rejection, and ``solid `` headers.
2. Adversarial malformed STL rejection (empty, truncated, trailing bytes, zero triangles,
   NaN/Inf/sNaN, malformed ASCII, bad UTF-8, bad shapes, symlink output target).
3. ``ImplantVNLib.logic.real_segmentation`` exact parity for ``_upsample_mask``,
   ``_downsample_volume``, and zero-allocation ``_mask_matches_upsampled`` against SciPy references.
4. Legacy-cache ``load_segmentation`` single-pass verified-handle reuse (zero redundant
   ``load_real_bundle`` / ``arrays.npz`` re-hash) and full fail-closed tamper/identity guards.
5. Synthetic speed guardrails, optional live ``real_lower``/``real_upper`` parity check,
   and Python 3.9 AST compliance.
"""
from __future__ import annotations

import ast
import hashlib
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest import mock

import numpy as np
import pytest
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "slicer" / "ImplantVN")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.geom.dicom_io import Volume  # noqa: E402
from ivn.mesh_io import MeshIOError, _deduplicate_stl_vertices, load_mesh, write_stl_binary  # noqa: E402
from ivn.seg_runner import SegRunnerConfig, SegmentationError, run_segmentation  # noqa: E402
from ImplantVNLib.logic import real_sample as rs  # noqa: E402
from ImplantVNLib.logic import real_segmentation as rseg  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ref_dedup(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    clean = np.asarray(coords, dtype=np.float64).copy()
    clean[clean == 0.0] = 0.0
    vertices, inverse = np.unique(clean, axis=0, return_inverse=True)
    return vertices, inverse.reshape(-1, 3).astype(np.int64, copy=False)


def _write_raw_binary_stl(path: Path, triangles_f32: np.ndarray, *, header_prefix: bytes = b"TEST BIN") -> None:
    header = header_prefix.ljust(80, b"\x00")[:80]
    tris = np.asarray(triangles_f32, dtype="<f4")
    chunks = [header, struct.pack("<I", len(tris))]
    zero_nrm = struct.pack("<3f", 0.0, 0.0, 0.0)
    zero_attr = struct.pack("<H", 0)
    for tri in tris:
        chunks.append(zero_nrm)
        chunks.append(tri.tobytes())
        chunks.append(zero_attr)
    path.write_bytes(b"".join(chunks))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _build_legacy_bundle_with_cache(
    root: Path,
    *,
    case_key: str = "real_lower",
    shape: Tuple[int, int, int] = (8, 10, 12),
    spacing_mm: float = 0.2,
    flip_seg_voxel: Tuple[int, int, int] = None,  # type: ignore[assignment]
    model_version: str = "DentalSegmentator@test-v1",
) -> Path:
    """Create a synthetic legacy bundle + matching nnUNet-style seg_cache without source fields."""
    d = root / case_key
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)
    vol_data = rng.integers(-1000, 3000, size=shape, dtype=np.int16)
    affine = np.diag([spacing_mm, spacing_mm, spacing_mm, 1.0])
    dcm_hash16 = "abcdef0123456789"
    case_id = f"BLUESKY-{'LOWER' if case_key == 'real_lower' else 'UPPER'}-{dcm_hash16[:8]}"
    pathway = "mandible" if case_key == "real_lower" else "maxilla"

    # Compute the exact resampled volume expected by _input_volume / _legacy_cache.
    big_vol = Volume(data=vol_data, affine=affine, spacing=(spacing_mm,) * 3, series_uid=case_id, provenance={})
    if vol_data.size > rseg.MAX_DIRECT_VOXELS:
        run_vol, orig_shape = rseg._downsample_volume(big_vol, rseg.RESAMPLE_SPACING_MM)
    else:
        run_vol, orig_shape = Volume(
            data=np.asarray(vol_data, dtype=np.float32),
            affine=affine.copy(),
            spacing=(spacing_mm,) * 3,
            series_uid=case_id,
            provenance={},
        ), None

    low_shape = run_vol.data.shape
    low_mandible = rng.random(low_shape) > 0.65
    low_canal = rng.random(low_shape) > 0.90
    if not low_mandible.any():
        low_mandible[0, 0, 0] = True
    if not low_canal.any():
        low_canal[0, 0, 1] = True

    # Populate legacy seg_cache using the real seg_runner writer (no internal format duplication).
    masks_arr = np.zeros(low_shape, dtype=np.uint8)
    masks_arr[low_mandible] = 2
    masks_arr[low_canal] = 5
    cfg = SegRunnerConfig(
        device="cpu",
        backend="nnunet_cli",
        cache_dir=d / "seg_cache",
        model_version=model_version,
        dataset_name=rseg.SEG_DATASET,
    )
    seg_res = run_segmentation(run_vol, cfg, runner_fn=lambda _vol, _dev, _cfg: masks_arr)
    low_mandible_cached = np.asarray(seg_res.labels["mandible"].data, dtype=bool)
    low_canal_cached = np.asarray(seg_res.labels["mandibular_canal"].data, dtype=bool)

    full_mandible = (
        rseg._upsample_mask(low_mandible_cached, orig_shape) if orig_shape is not None else low_mandible_cached.copy()
    )
    full_canal = (
        rseg._upsample_mask(low_canal_cached, orig_shape) if orig_shape is not None else low_canal_cached.copy()
    )
    if flip_seg_voxel is not None:
        full_mandible[flip_seg_voxel] = ~full_mandible[flip_seg_voxel]

    # Save arrays.npz (include dummy meshes to ensure legacy loader skips reading them).
    arrays_path = d / "arrays.npz"
    np.savez(
        arrays_path,
        volume_data=vol_data,
        volume_affine_lps=affine,
        mesh0_vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        mesh0_faces=np.array([[0, 1, 2]], dtype=np.int32),
    )

    meta_doc: Dict[str, Any] = {
        "format": rs.BUNDLE_FORMAT,
        "case_key": case_key,
        "case_id": case_id,
        "pathway": pathway,
        "data_kind": rs.REAL_DATA_KIND,
        "disclaimer_vi": rs.REAL_BANNER_VI,
        "mesh_names": ["m0"],
        "locks": {},
        "info": {
            "dims_kji": list(shape),
            "spacing_mm": [spacing_mm, spacing_mm, spacing_mm],
            "dcm_sha256_16": dcm_hash16,
            "meshes": [{"name": "m0", "n_vertices": 3, "n_faces": 1, "qc_ok": True, "inside_fov_fraction": 1.0}],
        },
    }
    meta_bytes = (json.dumps(meta_doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (d / "meta.json").write_bytes(meta_bytes)

    seg_npz_path = d / "seg.npz"
    np.savez_compressed(seg_npz_path, mask__mandible=full_mandible, mask__mandibular_canal=full_canal)

    seg_meta_bytes = (
        json.dumps(
            {
                "source": rseg.SEG_SOURCE_VI,
                "review_status": "draft_ai",
                "model_version": model_version,
                "voxels": {
                    "mandible": int(full_mandible.sum()),
                    "mandibular_canal": int(full_canal.sum()),
                },
                "input_resampled_mm": rseg.RESAMPLE_SPACING_MM if orig_shape is not None else None,
            },
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")
    (d / "seg_meta.json").write_bytes(seg_meta_bytes)

    # Legacy manifest: NO seg_input_sha256 field.
    man = {
        "format": rs.BUNDLE_FORMAT,
        "sha256": {
            "arrays.npz": rs._sha256(arrays_path),
            "meta.json": _sha256_bytes(meta_bytes),
            "seg.npz": rs._sha256(seg_npz_path),
            "seg_meta.json": _sha256_bytes(seg_meta_bytes),
        },
    }
    (d / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return d


# ---------------------------------------------------------------------------
# 1. Bit-exact STL vertex deduplication parity
# ---------------------------------------------------------------------------


def test_deduplicate_stl_float32_bit_exact_edge_cases() -> None:
    fmax = np.finfo(np.float32).max
    z0 = np.float32(0.0)
    nz0 = np.float32(-0.0)
    sub_pos = np.nextafter(z0, np.float32(1.0))
    sub_neg = np.nextafter(z0, np.float32(-1.0))
    one = np.float32(1.0)
    neg_one = np.float32(-1.0)
    # Specifically exercise embedded and trailing 0x00 bytes in IEEE-754 big-endian keys.
    pts = np.array(
        [
            [z0, z0, z0],
            [nz0, z0, nz0],
            [one, z0, z0],
            [one, z0, nz0],
            [one, z0, sub_pos],
            [one, z0, sub_neg],
            [neg_one, neg_one, neg_one],
            [neg_one, neg_one, np.nextafter(neg_one, np.float32(0.0))],
            [-fmax, -fmax, -fmax],
            [-fmax, -fmax, np.nextafter(-fmax, np.float32(0.0))],
            [fmax, fmax, fmax],
            [sub_neg, sub_pos, z0],
        ],
        dtype=np.float32,
    )
    rng = np.random.default_rng(7)
    idx = rng.integers(0, len(pts), size=(60, 3))
    coords = pts[idx].reshape(-1, 3)

    v_ref, f_ref = _ref_dedup(coords)
    v_got, f_got = _deduplicate_stl_vertices(coords)
    assert v_got.dtype == np.float64 and f_got.dtype == np.int64
    assert np.array_equal(v_got.view(np.uint64), v_ref.view(np.uint64))
    assert np.array_equal(f_got, f_ref)


def test_deduplicate_stl_float64_bit_exact_edge_cases() -> None:
    dmax = np.finfo(np.float64).max
    z0 = np.float64(0.0)
    nz0 = np.float64(-0.0)
    sub_pos = np.nextafter(z0, np.float64(1.0))
    sub_neg = np.nextafter(z0, np.float64(-1.0))
    pts = np.array(
        [
            [z0, z0, z0],
            [nz0, nz0, z0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, sub_pos],
            [1.0, 0.0, sub_neg],
            [-dmax, 0.0, dmax],
            [-dmax, 0.0, np.nextafter(-dmax, 0.0)],
            [-1.0, -1.0, -1.0],
            [1e-12, -1e-12, 1e12],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(99)
    coords = pts[rng.integers(0, len(pts), size=(45, 3))].reshape(-1, 3)
    v_ref, f_ref = _ref_dedup(coords)
    v_got, f_got = _deduplicate_stl_vertices(coords)
    assert np.array_equal(v_got.view(np.uint64), v_ref.view(np.uint64))
    assert np.array_equal(f_got, f_ref)


def test_binary_stl_solid_header_and_degenerate_face_contract(tmp_path: Path) -> None:
    p = tmp_path / "solid_hdr.stl"
    # Header begins with "solid " — must still be parsed as binary STL.
    tris = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0, 0.0], [-0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],  # degenerate (retained when strict=False)
        ],
        dtype=np.float32,
    )
    _write_raw_binary_stl(p, tris, header_prefix=b"solid disguised binary")
    with pytest.warns(RuntimeWarning, match="1 degenerate"):
        v, f = load_mesh(p, strict=False)
    v_ref, f_ref = _ref_dedup(tris.reshape(-1, 3))
    assert np.array_equal(v, v_ref)
    assert np.array_equal(f, f_ref)
    with pytest.raises(MeshIOError, match="1 degenerate"):
        load_mesh(p, strict=True)


# ---------------------------------------------------------------------------
# 2. Adversarial malformed STL rejection
# ---------------------------------------------------------------------------


def test_adversarial_malformed_stl_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty.stl"
    empty.write_bytes(b"")
    with pytest.raises(MeshIOError):
        load_mesh(empty)

    short_hdr = tmp_path / "short.stl"
    short_hdr.write_bytes(b"BINARY" + b"\x00" * 40)
    with pytest.raises(MeshIOError):
        load_mesh(short_hdr)

    zero_tri = tmp_path / "zero.stl"
    zero_tri.write_bytes(b"HDR".ljust(80, b"\x00") + struct.pack("<I", 0))
    with pytest.raises(MeshIOError, match="0 triangles"):
        load_mesh(zero_tri)

    trunc = tmp_path / "trunc.stl"
    trunc.write_bytes(b"HDR".ljust(80, b"\x00") + struct.pack("<I", 2) + b"\x00" * 50)
    with pytest.raises(MeshIOError):
        load_mesh(trunc)

    trailing = tmp_path / "trailing.stl"
    _write_raw_binary_stl(trailing, np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=np.float32))
    trailing.write_bytes(trailing.read_bytes() + b"\x00")
    with pytest.raises(MeshIOError):
        load_mesh(trailing)

    bad_utf8 = tmp_path / "bad_utf8.stl"
    bad_utf8.write_bytes(b"solid bad\xff\xfe\nendsolid bad\n")
    with pytest.raises(MeshIOError):
        load_mesh(bad_utf8)

    trunc_ascii = tmp_path / "trunc_ascii.stl"
    trunc_ascii.write_text("solid x\n  facet normal 0 0 1\n    outer loop\n      vertex 0 0 0\n", encoding="utf-8")
    with pytest.raises(MeshIOError):
        load_mesh(trunc_ascii)

    nan_ascii = tmp_path / "nan_ascii.stl"
    nan_ascii.write_text(
        "solid x\n  facet normal 0 0 1\n    outer loop\n"
        "      vertex nan 0 0\n      vertex 1 0 0\n      vertex 0 1 0\n"
        "    endloop\n  endfacet\nendsolid x\n",
        encoding="utf-8",
    )
    with pytest.raises(MeshIOError):
        load_mesh(nan_ascii)


@pytest.mark.parametrize(
    "bad_bits",
    [
        0x7F800000,  # +inf
        0xFF800000,  # -inf
        0x7FC00000,  # +qNaN
        0x7F800001,  # +sNaN
        0xFFFFFFFF,  # -NaN
    ],
)
def test_binary_stl_nonfinite_float32_bit_patterns_rejected(tmp_path: Path, bad_bits: int) -> None:
    bad_val = np.uint32(bad_bits).view(np.float32)
    tris = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, float(bad_val), 0.0]]], dtype=np.float32)
    # Write raw uint32 bit pattern directly to preserve exact sNaN payload.
    tris[0, 2, 1] = bad_val
    p = tmp_path / f"bad_{bad_bits:08x}.stl"
    _write_raw_binary_stl(p, tris)
    with pytest.raises(MeshIOError, match="NaN or infinite"):
        load_mesh(p)


def test_deduplicate_stl_rejects_bad_shapes_and_nonfinite_float64() -> None:
    with pytest.raises(MeshIOError):
        _deduplicate_stl_vertices(np.empty((0, 3), dtype=np.float32))
    with pytest.raises(MeshIOError):
        _deduplicate_stl_vertices(np.zeros((3, 2), dtype=np.float32))
    with pytest.raises(MeshIOError):
        _deduplicate_stl_vertices(np.array([[0.0, 0.0, np.inf], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64))


def test_write_stl_binary_still_rejects_symlink_output(tmp_path: Path) -> None:
    real = tmp_path / "real.stl"
    link = tmp_path / "link.stl"
    real.write_bytes(b"")
    try:
        link.symlink_to(real)
    except OSError:
        pytest.skip("symlinks unavailable on this host")
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    f = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(MeshIOError, match="symbolic link"):
        write_stl_binary(link, v, f)


# ---------------------------------------------------------------------------
# 3. real_segmentation upsample / downsample / zero-alloc match parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src_shape", "dst_shape"),
    [
        ((5, 6, 7), (5, 6, 7)),
        ((5, 6, 7), (10, 12, 14)),
        ((4, 5, 6), (4, 10, 24)),
        ((3, 4, 5), (12, 8, 5)),
        ((5, 7, 9), (11, 13, 17)),  # non-integer fallback
    ],
)
def test_upsample_mask_exact_scipy_parity(src_shape: Tuple[int, int, int], dst_shape: Tuple[int, int, int]) -> None:
    rng = np.random.default_rng(17)
    m = rng.random(src_shape) > 0.6
    ref = ndimage.zoom(
        m.astype(np.uint8),
        [o / n for o, n in zip(dst_shape, src_shape)],
        order=0,
        grid_mode=True,
        mode="nearest",
    ).astype(bool)
    got = rseg._upsample_mask(m, dst_shape)
    assert got.dtype == np.bool_ and got.shape == dst_shape
    assert np.array_equal(got, ref)
    assert rseg._mask_matches_upsampled(got, m, dst_shape) is True


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16])
def test_downsample_volume_exact_bit_parity_for_integer_dtypes(dtype: Any) -> None:
    rng = np.random.default_rng(23)
    info = np.iinfo(dtype)
    data = rng.integers(info.min, info.max + 1, size=(12, 14, 16), dtype=dtype)
    data[0, 0, 0] = info.min
    data[1, 1, 1] = info.max
    aff = np.diag([0.2, 0.2, 0.2, 1.0])
    vol = Volume(data=data, affine=aff, spacing=(0.2, 0.2, 0.2), series_uid="SYN", provenance={})

    nv, orig_shape = rseg._downsample_volume(vol, 0.4)
    ref = ndimage.zoom(
        data,
        [0.5, 0.5, 0.5],
        output=np.float32,
        order=1,
        grid_mode=True,
        mode="nearest",
    )
    assert orig_shape == data.shape
    assert nv.data.dtype == np.float32
    assert np.array_equal(nv.data.view(np.uint32), ref.view(np.uint32))


def test_mask_matches_upsampled_detects_every_octant_and_bad_bytes() -> None:
    rng = np.random.default_rng(31)
    low = rng.random((4, 5, 6)) > 0.5
    full = rseg._upsample_mask(low, (8, 10, 12))
    assert rseg._mask_matches_upsampled(full, low, (8, 10, 12)) is True
    for d0 in (0, 1):
        for d1 in (0, 1):
            for d2 in (0, 1):
                tampered = full.copy()
                tampered[2 + d0, 4 + d1, 6 + d2] = ~tampered[2 + d0, 4 + d1, 6 + d2]
                assert rseg._mask_matches_upsampled(tampered, low, (8, 10, 12)) is False
    # Non-contiguous view still passes when identical, fails on flip.
    assert rseg._mask_matches_upsampled(np.asfortranarray(full), low, (8, 10, 12)) is True
    # Non-canonical bool byte (0x02) must fail closed on uint8 comparison.
    non_canon = full.view(np.uint8).copy()
    non_canon[non_canon == 1] = 2
    assert rseg._mask_matches_upsampled(non_canon.view(np.bool_), low, (8, 10, 12)) is False
    # Same-resolution branch (shape_orig=None)
    assert rseg._mask_matches_upsampled(low.copy(), low, None) is True
    low_bad = low.copy()
    low_bad[0, 0, 0] = ~low_bad[0, 0, 0]
    assert rseg._mask_matches_upsampled(low_bad, low, None) is False


# ---------------------------------------------------------------------------
# 4. Legacy-cache load_segmentation: single-pass handle reuse & tamper guards
# ---------------------------------------------------------------------------


def test_legacy_load_segmentation_reuses_verified_handle_without_load_real_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rseg, "MAX_DIRECT_VOXELS", 100)  # force downsample + upsample path
    d = _build_legacy_bundle_with_cache(tmp_path)
    with mock.patch.object(rseg, "load_real_bundle", side_effect=AssertionError("must not reload bundle")):
        seg = rseg.load_segmentation(d)
    assert seg is not None
    assert set(seg["masks"]) == {"mandible", "mandibular_canal"}
    assert seg["meta"]["review_status"] == "draft_ai"
    assert seg["meta"]["input_sha256"]


def test_legacy_load_segmentation_fail_closed_tamper_and_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rseg, "MAX_DIRECT_VOXELS", 100)
    d = _build_legacy_bundle_with_cache(tmp_path / "ok")
    # Single voxel flip in seg.npz (with updated manifest hash) must be rejected by cache comparison.
    d_bad_vox = _build_legacy_bundle_with_cache(tmp_path / "bad_vox", flip_seg_voxel=(1, 2, 3))
    with pytest.raises(rs.RealSampleError, match="Mask cũ khác cache"):
        rseg.load_segmentation(d_bad_vox)

    # Wrong manifest format must fail closed.
    d_fmt = _build_legacy_bundle_with_cache(tmp_path / "bad_fmt")
    man = json.loads((d_fmt / "manifest.json").read_text(encoding="utf-8"))
    man["format"] = "tampered-format/999"
    (d_fmt / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(rs.RealSampleError, match="định dạng"):
        rseg.load_segmentation(d_fmt)

    # Tampered arrays.npz must fail SHA-256 check.
    (d / "arrays.npz").write_bytes((d / "arrays.npz").read_bytes() + b"x")
    with pytest.raises(rs.RealSampleError, match="sha256"):
        rseg.load_segmentation(d)

    # Cancellation callback honored.
    d_cancel = _build_legacy_bundle_with_cache(tmp_path / "cancel")
    with pytest.raises(Exception, match="cancelled|hủy|Cancel"):
        rseg.load_segmentation(d_cancel, cancel_requested=lambda: True)


def test_legacy_load_segmentation_rejects_clinic_data_kind_and_mismatched_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rseg, "MAX_DIRECT_VOXELS", 100)
    d = _build_legacy_bundle_with_cache(tmp_path / "mismatch")
    renamed = tmp_path / "wrong_name"
    d.rename(renamed)
    with pytest.raises(rs.RealSampleError, match="ID volume cũ"):
        rseg.load_segmentation(renamed)

    d_clinic = _build_legacy_bundle_with_cache(tmp_path / "clinic")
    meta_doc = json.loads((d_clinic / "meta.json").read_text(encoding="utf-8"))
    meta_doc["data_kind"] = rs.CLINIC_DATA_KIND
    meta_doc["case_key"] = "clinic_lower_" + "0" * 32
    meta_bytes = json.dumps(meta_doc).encode("utf-8")
    (d_clinic / "meta.json").write_bytes(meta_bytes)
    man = json.loads((d_clinic / "manifest.json").read_text(encoding="utf-8"))
    man["sha256"]["meta.json"] = _sha256_bytes(meta_bytes)
    (d_clinic / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(rs.RealSampleError):
        rseg.load_segmentation(d_clinic)


# ---------------------------------------------------------------------------
# 5. Speedups, live real_lower/real_upper parity, and Python 3.9 AST
# ---------------------------------------------------------------------------


def test_synthetic_speedup_dedup_and_upsample() -> None:
    rng = np.random.default_rng(2026)
    pool = rng.uniform(-50.0, 50.0, size=(12000, 3)).astype(np.float32)
    coords = pool[rng.integers(0, len(pool), size=(60000, 3))].reshape(-1, 3)
    t0 = time.perf_counter()
    v_ref, f_ref = _ref_dedup(coords)
    t_ref = time.perf_counter() - t0
    t1 = time.perf_counter()
    v_fast, f_fast = _deduplicate_stl_vertices(coords)
    t_fast = time.perf_counter() - t1
    assert np.array_equal(v_fast.view(np.uint64), v_ref.view(np.uint64))
    assert np.array_equal(f_fast, f_ref)
    assert t_fast < t_ref, f"expected faster dedup: fast={t_fast:.3f}s vs ref={t_ref:.3f}s"

    low = rng.random((48, 56, 56)) > 0.7
    t2 = time.perf_counter()
    ref_up = ndimage.zoom(low.astype(np.uint8), (2.0, 2.0, 2.0), order=0, grid_mode=True, mode="nearest").astype(bool)
    t_scipy = time.perf_counter() - t2
    t3 = time.perf_counter()
    fast_up = rseg._upsample_mask(low, (96, 112, 112))
    ok_match = rseg._mask_matches_upsampled(fast_up, low, (96, 112, 112))
    t_rep = time.perf_counter() - t3
    assert ok_match is True and np.array_equal(fast_up, ref_up)
    assert t_rep < t_scipy, f"expected faster upsample+match: fast={t_rep:.3f}s vs scipy={t_scipy:.3f}s"


@pytest.mark.parametrize("case_key", ("real_lower", "real_upper"))
def test_live_real_bundle_segmentation_single_pass_if_available(case_key: str) -> None:
    bdir = rs.real_bundle_dir(case_key)
    if not (bdir / "manifest.json").is_file():
        pytest.skip(f"{case_key} bundle not present locally")
    meta_doc = json.loads((bdir / "meta.json").read_text(encoding="utf-8"))
    dims = tuple(meta_doc["info"]["dims_kji"])
    with mock.patch.object(rseg, "load_real_bundle", side_effect=AssertionError("must not reload bundle")):
        seg = rseg.load_segmentation(bdir)
    assert seg is not None
    assert seg["meta"]["review_status"] == "draft_ai"
    seg_meta = json.loads((bdir / "seg_meta.json").read_text(encoding="utf-8"))
    for k, m in seg["masks"].items():
        assert m.dtype == np.bool_ and m.shape == dims
    for k, expected_vox in seg_meta["voxels"].items():
        assert int(seg["masks"][k].sum()) == int(expected_vox)


def test_s3_perf_9_python39_ast_compliance() -> None:
    targets = (
        "ivn/mesh_io.py",
        "slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py",
        "tests/test_s3_perf_9_open_case_speedup.py",
    )
    for rel in targets:
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"{rel}:{node.lineno} bare except"


# ---------------------------------------------------------------------------
# 6. Adversarial pre-audit regressions (endianness, strides, bool canonicalization, symlinks)
# ---------------------------------------------------------------------------


def test_deduplicate_stl_endian_noncontiguous_readonly_and_s24_nul_stress() -> None:
    rng = np.random.default_rng(31415)
    vals32 = np.array(
        [
            0.0,
            -0.0,
            np.nextafter(np.float32(0.0), np.float32(1.0)),
            np.nextafter(np.float32(0.0), np.float32(-1.0)),
            np.nextafter(np.finfo(np.float32).tiny, np.float32(0.0)),
            -np.nextafter(np.finfo(np.float32).tiny, np.float32(0.0)),
            0.5,
            -0.5,
            1.0,
            -1.0,
            1024.0,
            -1024.0,
            np.finfo(np.float32).max,
            -np.finfo(np.float32).max,
        ],
        dtype=np.float32,
    )
    vals64 = np.array(
        [
            0.0,
            -0.0,
            np.nextafter(0.0, 1.0),
            np.nextafter(0.0, -1.0),
            np.nextafter(np.finfo(np.float64).tiny, 0.0),
            -np.nextafter(np.finfo(np.float64).tiny, 0.0),
            0.5,
            -0.5,
            1.0,
            -1.0,
            1e-300,
            -1e-300,
            np.finfo(np.float64).max,
            -np.finfo(np.float64).max,
        ],
        dtype=np.float64,
    )
    base32 = vals32[rng.integers(0, len(vals32), size=(150, 3))]
    base64 = vals64[rng.integers(0, len(vals64), size=(150, 3))]
    ro32 = base32.copy()
    ro32.setflags(write=False)
    ro64 = base64.astype(">f8")
    ro64.setflags(write=False)

    for arr in (
        base32.astype("<f4"),
        base32.astype(">f4"),
        np.asfortranarray(base32),
        np.asfortranarray(base32.astype(">f4")),
        np.repeat(base32, 2, axis=0)[::2],
        base32[::-1],
        ro32,
        np.zeros((3, 3), dtype=np.float32),
        base64.astype("<f8"),
        base64.astype(">f8"),
        np.asfortranarray(base64),
        np.asfortranarray(base64.astype(">f8")),
        np.repeat(base64, 2, axis=0)[::2],
        base64[::-1],
        ro64,
        np.zeros((3, 3), dtype=np.float64),
    ):
        v_ref, f_ref = _ref_dedup(arr)
        v_got, f_got = _deduplicate_stl_vertices(arr)
        assert np.array_equal(v_got.view(np.uint64), v_ref.view(np.uint64))
        assert np.array_equal(f_got, f_ref)
        assert not np.any(v_got.view(np.uint64) == 0x8000000000000000)


@pytest.mark.parametrize(
    "bad_bits",
    [
        0x7FF0000000000000,  # +inf
        0xFFF0000000000000,  # -inf
        0x7FF8000000000000,  # +qNaN
        0x7FF0000000000001,  # +sNaN
        0xFFF0000000000001,  # -sNaN
        0xFFFFFFFFFFFFFFFF,  # -NaN
    ],
)
@pytest.mark.parametrize("dt", ["<f8", ">f8"])
def test_deduplicate_stl_nonfinite_float64_endian_noncontig_rejected(bad_bits: int, dt: str) -> None:
    arr = np.zeros((3, 3), dtype=dt)
    arr.view("<u8" if dt == "<f8" else ">u8")[1, 2] = bad_bits
    with pytest.raises(MeshIOError, match="NaN or infinite"):
        _deduplicate_stl_vertices(np.asfortranarray(arr))


@pytest.mark.parametrize(
    ("src_shape", "dst_shape"),
    [
        ((1, 1, 1), (1, 1, 1)),
        ((1, 2, 3), (5, 3, 9)),
        ((2, 4, 6), (1, 2, 3)),
        ((3, 4, 5), (9, 12, 25)),
        ((2, 3, 4), (3, 6, 8)),
        ((10, 10, 4), (25, 15, 6)),  # half-integer ties
        ((17, 19, 23), (33, 39, 45)),
    ],
)
def test_upsample_mask_edge_shapes_ties_and_noncontig_parity(
    src_shape: Tuple[int, int, int], dst_shape: Tuple[int, int, int]
) -> None:
    rng = np.random.default_rng(2027)
    m = rng.random(src_shape) > 0.5
    ref = ndimage.zoom(
        m.astype(np.uint8),
        [o / n for o, n in zip(dst_shape, src_shape)],
        order=0,
        grid_mode=True,
        mode="nearest",
    ).astype(bool)
    for arr in (m, np.asfortranarray(m)):
        got = rseg._upsample_mask(arr, dst_shape)
        assert np.array_equal(got.view(np.uint8), ref.view(np.uint8))
        assert rseg._mask_matches_upsampled(got, arr, dst_shape) is True


def test_upsample_mask_canonicalizes_bool_and_rejects_non_int_shape() -> None:
    bad_low = np.array([[[2, 0], [0, 1]]], dtype=np.uint8).view(np.bool_)
    up_exact = rseg._upsample_mask(bad_low, (2, 4, 4))
    up_sep = rseg._upsample_mask(bad_low, (2, 5, 5))
    assert set(np.unique(up_exact.view(np.uint8)).tolist()).issubset({0, 1})
    assert set(np.unique(up_sep.view(np.uint8)).tolist()).issubset({0, 1})

    # Even if both sides carry 0x02, untrusted mask must fail closed against canonicalized low_res.
    assert rseg._mask_matches_upsampled(up_exact.view(np.uint8).copy().view(np.bool_), bad_low, (2, 4, 4)) is True
    forged = np.where(up_exact, np.uint8(2), np.uint8(0)).view(np.bool_)
    assert rseg._mask_matches_upsampled(forged, bad_low, (2, 4, 4)) is False
    assert rseg._mask_matches_upsampled(up_exact[:, :, :3], bad_low, (2, 4, 4)) is False

    with pytest.raises(rseg.SegmentationUnavailable):
        rseg._upsample_mask(np.zeros((2, 2, 2), dtype=bool), (4.5, 4, 4))
    with pytest.raises(rseg.SegmentationUnavailable):
        rseg._upsample_mask(np.zeros((2, 2, 2), dtype=bool), (True, 4, 4))


def test_downsample_volume_big_endian_and_forder_parity() -> None:
    rng = np.random.default_rng(77)
    for dt in (np.int16, ">i2", ">u2"):
        info = np.iinfo(dt)
        extremes = np.array([info.min, info.min + 1, 0, 1, info.max - 1, info.max], dtype=dt)
        arr = np.asfortranarray(extremes[rng.integers(0, len(extremes), size=(8, 10, 12))])
        vol = Volume(arr, np.diag([0.2, 0.2, 0.2, 1.0]), (0.2, 0.2, 0.2), "SYN-BE")
        nv, _ = rseg._downsample_volume(vol, 0.4)
        ref = ndimage.zoom(arr, (0.5, 0.5, 0.5), output=np.float32, order=1, grid_mode=True, mode="nearest")
        assert np.array_equal(nv.data.view(np.uint32), ref.view(np.uint32))


def test_legacy_load_segmentation_rejects_symlinks_dirs_spacing_profile_and_bad_bool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rseg, "MAX_DIRECT_VOXELS", 100)

    # 1. Tampered spacing_mm (updated manifest hash) -> cache miss / fail closed.
    d_sp = _build_legacy_bundle_with_cache(tmp_path / "sp")
    md = json.loads((d_sp / "meta.json").read_text(encoding="utf-8"))
    md["info"]["spacing_mm"] = [0.3, 0.2, 0.2]
    mb = json.dumps(md).encode("utf-8")
    (d_sp / "meta.json").write_bytes(mb)
    man = json.loads((d_sp / "manifest.json").read_text(encoding="utf-8"))
    man["sha256"]["meta.json"] = _sha256_bytes(mb)
    (d_sp / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(rs.RealSampleError):
        rseg.load_segmentation(d_sp)

    # 2. Tampered inference_profile dataset_name in cache -> fail closed.
    d_prof = _build_legacy_bundle_with_cache(tmp_path / "prof")
    cmeta_path = next((d_prof / "seg_cache").glob("*.meta.json"))
    cmeta = json.loads(cmeta_path.read_text(encoding="utf-8"))
    cmeta["inference_profile"]["dataset_name"] = "Dataset999_Tampered"
    cmeta_path.write_text(json.dumps(cmeta), encoding="utf-8")
    with pytest.raises(rs.RealSampleError):
        rseg.load_segmentation(d_prof)

    # 3. Non-canonical bool byte 0x02 inside seg.npz (updated manifest hash) -> fail closed.
    d_nc = _build_legacy_bundle_with_cache(tmp_path / "nc")
    with np.load(d_nc / "seg.npz", allow_pickle=False) as z:
        m_mand = z["mask__mandible"].copy()
        m_can = z["mask__mandibular_canal"].copy()
    mu = m_mand.view(np.uint8).copy()
    mu[mu == 1] = 2
    np.savez_compressed(d_nc / "seg.npz", mask__mandible=mu.view(np.bool_), mask__mandibular_canal=m_can)
    man = json.loads((d_nc / "manifest.json").read_text(encoding="utf-8"))
    man["sha256"]["seg.npz"] = rs._sha256(d_nc / "seg.npz")
    (d_nc / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(rs.RealSampleError, match="Mask cũ khác cache"):
        rseg.load_segmentation(d_nc)

    # 4. Non-string case_id -> fail closed with RealSampleError.
    d_int = _build_legacy_bundle_with_cache(tmp_path / "int_cid")
    md = json.loads((d_int / "meta.json").read_text(encoding="utf-8"))
    md["case_id"] = 123
    mb = json.dumps(md).encode("utf-8")
    (d_int / "meta.json").write_bytes(mb)
    man = json.loads((d_int / "manifest.json").read_text(encoding="utf-8"))
    man["sha256"]["meta.json"] = _sha256_bytes(mb)
    (d_int / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(rs.RealSampleError, match="Thiếu ID ca"):
        rseg.load_segmentation(d_int)

    # 5. Directory replacing arrays.npz -> RealSampleError (not raw IsADirectoryError).
    d_dir = _build_legacy_bundle_with_cache(tmp_path / "dir_arr")
    (d_dir / "arrays.npz").unlink()
    (d_dir / "arrays.npz").mkdir()
    with pytest.raises(rs.RealSampleError, match="tệp thường"):
        rseg.load_segmentation(d_dir)

    # 6. Leaf symlink arrays.npz and dangling symlink seg.npz -> RealSampleError.
    d_sym = _build_legacy_bundle_with_cache(tmp_path / "sym")
    outside = tmp_path / "outside_arrays.npz"
    (d_sym / "arrays.npz").rename(outside)
    try:
        (d_sym / "arrays.npz").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this host")
    with pytest.raises(rs.RealSampleError, match="symlink"):
        rseg.load_segmentation(d_sym)

    d_dang = tmp_path / "dangling"
    d_dang.mkdir()
    (d_dang / "seg.npz").symlink_to(tmp_path / "does_not_exist.npz")
    with pytest.raises(rs.RealSampleError, match="symlink"):
        rseg.load_segmentation(d_dang)

    # 7. Symlinked seg_cache -> fail closed.
    d_sc = _build_legacy_bundle_with_cache(tmp_path / "sym_cache")
    ext_cache = tmp_path / "ext_cache"
    (d_sc / "seg_cache").rename(ext_cache)
    (d_sc / "seg_cache").symlink_to(ext_cache, target_is_directory=True)
    with pytest.raises((rs.RealSampleError, SegmentationError), match="symlink|cache|liên kết"):
        rseg.load_segmentation(d_sc)
