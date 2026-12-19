"""S3-PERF-13 tests: zero-cache bijective chunked SHA-256 verification in ivn.geom.batch."""
from __future__ import annotations

import ctypes
import gc
import hashlib
import threading
import weakref

import numpy as np
import pytest

from ivn.geom import batch as batch_mod
from ivn.geom.batch import (
    BatchClearanceEvaluator,
    _STATE_HASH_CHUNK_ELEMS,
    _mask_sha256_digest,
    _mask_state_digest,
)
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import Implant, _TruncatedSinusMask, clearance_to_structure
from ivn.geom.grid import GeometryError, LabelMap


def _make_vol_and_mask(shape: tuple[int, int, int] = (32, 32, 32)) -> tuple[Volume, np.ndarray]:
    vol = Volume(
        np.zeros(shape, dtype=np.float32),
        np.diag([0.3, 0.3, 0.3, 1.0]),
        (0.3, 0.3, 0.3),
        "SYN-S3-PERF-13",
    )
    arr = np.zeros(shape, dtype=bool)
    arr[20, 5:27, 5:27] = True
    return vol, arr


def _bytes_backed_bool(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
    raw = arr.tobytes(order="C")
    return raw, np.frombuffer(raw, dtype=bool).reshape(arr.shape)


def test_raw_sha256_digest_exact_parity_all_layouts() -> None:
    rng = np.random.default_rng(1301)
    base = rng.integers(0, 2, size=(10, 12, 14), dtype=np.uint8).astype(bool)
    expected = hashlib.sha256(base.tobytes(order="C")).digest()

    # C-contiguous writeable & bytes-backed immutable
    assert _mask_sha256_digest(base) == expected
    raw_b, imm = _bytes_backed_bool(base)
    assert _mask_sha256_digest(imm) == expected

    # Fortran order, negative strides, strided view, _TruncatedSinusMask
    f_arr = np.asfortranarray(base)
    assert not f_arr.flags.c_contiguous
    assert _mask_sha256_digest(f_arr) == expected

    rev_view = base[::-1, ::-1, ::-1]
    assert _mask_sha256_digest(rev_view) == hashlib.sha256(rev_view.tobytes(order="C")).digest()

    big = np.zeros((20, 24, 28), dtype=bool)
    big[::2, ::2, ::2] = base
    strided = big[::2, ::2, ::2]
    assert not strided.flags.c_contiguous
    assert _mask_sha256_digest(strided) == expected

    trunc = imm.view(_TruncatedSinusMask)
    assert _mask_sha256_digest(trunc) == expected

    # Non-canonical uint8 bytes viewed as bool (0x02 != 0x01)
    u8 = base.view(np.uint8).copy()
    u8[0, 0, 0] = 2
    b_noncanon = u8.view(bool)
    assert _mask_sha256_digest(b_noncanon) == hashlib.sha256(u8.tobytes(order="C")).digest()
    assert _mask_sha256_digest(b_noncanon) != expected

    # Empty & 1D/2D
    assert _mask_sha256_digest(np.zeros((0, 4, 4), dtype=bool)) == hashlib.sha256(b"").digest()
    arr_1d = rng.integers(0, 2, size=(37,), dtype=np.uint8).astype(bool)
    assert _mask_sha256_digest(arr_1d) == hashlib.sha256(arr_1d.tobytes(order="C")).digest()
    arr_2d = rng.integers(0, 2, size=(7, 9), dtype=np.uint8).astype(bool)
    assert _mask_sha256_digest(arr_2d) == hashlib.sha256(arr_2d.tobytes(order="C")).digest()
    del raw_b, imm, trunc


def test_bytes_backed_cache_removed_and_always_rehashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for removed in (
        "_IMMUTABLE_RAW_SHA256_CACHE",
        "_IMMUTABLE_STATE_DIGEST_CACHE",
        "_MAX_IMMUTABLE_CACHE_ENTRIES",
        "_CACHE_LOCK",
        "_is_strictly_immutable_array",
        "_array_cache_meta",
        "_immutable_snapshot",
        "_lookup_immutable_cache",
        "_store_immutable_cache",
    ):
        assert not hasattr(batch_mod, removed), f"stale cache symbol remains: {removed}"

    calls = 0
    real_sha256 = hashlib.sha256

    def _counting_sha256(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_sha256(*args, **kwargs)

    monkeypatch.setattr(batch_mod.hashlib, "sha256", _counting_sha256)

    src = np.zeros((16, 16, 16), dtype=bool)
    src[3, 5, 7] = True
    raw_b = src.tobytes(order="C")
    imm = np.frombuffer(raw_b, dtype=bool).reshape(src.shape)
    imm_slice = imm[2:10, 2:10, 2:10]
    imm_trunc = imm.view(_TruncatedSinusMask)
    imm_bc = np.broadcast_to(np.frombuffer(bytes(16), dtype=bool), (4, 16))

    # Every call re-hashes directly (zero cross-call cache) with identical exact digests.
    calls = 0
    d_raw = [_mask_sha256_digest(imm) for _ in range(5)]
    assert calls == 5
    assert len(set(d_raw)) == 1
    assert d_raw[0] == real_sha256(raw_b).digest()

    calls = 0
    d_state = [_mask_state_digest(imm) for _ in range(5)]
    assert calls == 5
    assert len(set(d_state)) == 1

    # Sub-view slice, _TruncatedSinusMask, and broadcast_to all match directly.
    calls = 0
    assert _mask_state_digest(imm_slice) == _mask_state_digest(imm_slice)
    assert calls == 2
    calls = 0
    assert _mask_state_digest(imm_trunc) == _mask_state_digest(imm_trunc)
    assert calls == 2
    calls = 0
    assert _mask_sha256_digest(imm_bc) == _mask_sha256_digest(imm_bc)
    assert calls == 2

    # BatchClearanceEvaluator works identically on bytes-backed immutable masks.
    vol = Volume(
        np.zeros((16, 16, 16), dtype=np.float32),
        np.diag([0.3, 0.3, 0.3, 1.0]),
        (0.3, 0.3, 0.3),
        "SYN-S3-PERF-13",
    )
    lm = LabelMap(imm, vol.affine)
    calls = 0
    ev = BatchClearanceEvaluator(lm, vol, ((0, 0, 0), (16, 16, 16)), structure_name="canal")
    assert calls == 1
    assert ev.is_empty is False
    assert ev.uses_batch_edt is True
    imp = Implant((2.4, 2.4, 1.0), (2.4, 2.4, 3.0), 1.0)
    r1 = ev.measure(imp, error_budget_mm=0.0)
    r2 = ev.measure(imp, error_budget_mm=0.0)
    assert calls > 1
    assert r1 == r2

    # No global reference retained after dropping objects.
    weak_imm = weakref.ref(imm)
    del ev, lm, imm_trunc, imm_slice, imm_bc, imm
    gc.collect()
    assert weak_imm() is None
    del raw_b


def test_numpy126_bytes_data_setter_writable_view_cannot_poison_evaluator() -> None:
    """Regression for Opus P1: on NumPy < 2.0, ``arr.data = <bytes>`` with a prior
    writable view mutates a supposedly read-only bytes-backed array in place.
    """
    vol, init_mask = _make_vol_and_mask()
    arr = np.empty_like(init_mask)
    raw_bytes = init_mask.tobytes(order="C")
    if int(np.__version__.split(".")[0]) >= 2:
        pytest.skip("ndarray.data setter removed in NumPy >= 2.0")
    arr.data = raw_bytes
    w = arr.view()
    assert w.flags.writeable is True
    arr.setflags(write=False)
    assert arr.flags.writeable is False
    assert arr.base is raw_bytes

    imp_base = Implant((4.8, 4.8, 1.8), (4.8, 4.8, 4.2), 1.2)
    imp_hit = Implant((4.8, 4.8, 1.8), (4.8, 4.8, 4.4), 1.2)
    ev = BatchClearanceEvaluator(
        LabelMap(arr, vol.affine), vol, ((0, 0, 0), (32, 32, 32)), structure_name="canal"
    )
    assert ev.uses_batch_edt is True
    assert ev.measure(imp_base, error_budget_mm=0.0)["collision"] is False
    d_before = _mask_state_digest(arr)
    r_before = _mask_sha256_digest(arr)

    # Mutate the backing bytes object through the writable view created before setflags(write=False).
    w[15, 16, 16] = True
    assert _mask_state_digest(arr) != d_before
    assert _mask_sha256_digest(arr) != r_before
    got = ev.measure(imp_hit, error_budget_mm=0.0)
    ref = clearance_to_structure(
        imp_hit, LabelMap(arr, vol.affine), vol, error_budget_mm=0.0, structure_name="canal"
    )
    assert got["collision"] is True and got["value_mm"] == 0.0
    assert got == ref


def test_bijective_chunked_digest_faster_than_raw_sha256() -> None:
    import time

    # Sparse 32 MiB bool mask mirroring real CBCT nerve/sinus labelmaps.
    mask = np.zeros((128, 512, 512), dtype=bool)
    mask[60:64, 240:270, 240:270] = True
    d_before = _mask_state_digest(mask)

    t0 = time.perf_counter()
    raw_d = _mask_sha256_digest(mask)
    t_raw = time.perf_counter() - t0

    t1 = time.perf_counter()
    fast_d = _mask_state_digest(mask)
    t_fast = time.perf_counter() - t1

    assert raw_d == hashlib.sha256(memoryview(mask).cast("B")).digest()
    assert fast_d == d_before
    assert t_fast < t_raw, f"expected chunked digest ({t_fast:.4f}s) < raw ({t_raw:.4f}s)"

    # 1-voxel change sensitivity on the same 32 MiB mask.
    mask[100, 123, 456] = True
    assert _mask_state_digest(mask) != d_before


def test_gc_id_reuse_never_collides() -> None:
    # Repeatedly allocate and drop bytes-backed arrays to force id() reuse.
    for i in range(256):
        data = bytearray(64)
        data[i % 64] = 1
        raw_b = bytes(data)
        arr = np.frombuffer(raw_b, dtype=bool).reshape((4, 4, 4))
        expected_raw = hashlib.sha256(raw_b).digest()
        assert _mask_sha256_digest(arr) == expected_raw
        assert _mask_sha256_digest(arr) == expected_raw
        s1 = _mask_state_digest(arr)
        s2 = _mask_state_digest(arr)
        assert s1 == s2
        assert s1 == _mask_state_digest(arr.copy())
        del arr, raw_b
        if i % 16 == 0:
            gc.collect()
    gc.collect()


def test_shape_stride_dtype_reinterpretation_changes_state_digest() -> None:
    raw_b = bytes([0, 1] * 8)
    arr = np.frombuffer(raw_b, dtype=bool).reshape((2, 2, 4))

    d_raw_1 = _mask_sha256_digest(arr)
    d_state_1 = _mask_state_digest(arr)

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        arr.shape = (4, 2, 2)
        assert _mask_sha256_digest(arr) == d_raw_1  # same flat C bytes
        assert _mask_state_digest(arr) != d_state_1  # shape changed

        arr.dtype = np.uint8
        assert _mask_state_digest(arr) != d_state_1  # dtype changed
    del arr, raw_b
    gc.collect()


def test_detects_mutations_across_all_backing_types() -> None:
    # 1. Writeable array
    w = np.zeros((4, 4, 4), dtype=bool)
    d0 = _mask_state_digest(w)
    r0 = _mask_sha256_digest(w)
    w[0, 0, 0] ^= True
    assert _mask_state_digest(w) != d0
    assert _mask_sha256_digest(w) != r0

    # 2. owndata=True with setflags(write=False), toggled back to writeable
    owned_ro = np.zeros((4, 4, 4), dtype=bool)
    owned_ro.setflags(write=False)
    d_owned = _mask_state_digest(owned_ro)
    r_owned = _mask_sha256_digest(owned_ro)
    owned_ro.setflags(write=True)
    owned_ro[0, 0, 0] ^= True
    owned_ro.setflags(write=False)
    assert _mask_state_digest(owned_ro) != d_owned
    assert _mask_sha256_digest(owned_ro) != r_owned

    # 3. Read-only view (1-hop & multi-hop) over writeable base
    base = np.zeros((8, 8, 8), dtype=bool)
    rv1 = base.view()
    rv1.setflags(write=False)
    rv2 = rv1[::2, ::2, ::2]
    rv2.setflags(write=False)
    d_rv2 = _mask_state_digest(rv2)
    r_rv2 = _mask_sha256_digest(rv2)
    base[0, 0, 0] = True
    assert _mask_state_digest(rv2) != d_rv2
    assert _mask_sha256_digest(rv2) != r_rv2

    # 4. bytearray-backed & memoryview(bytearray)-backed read-only arrays
    ba = bytearray(64)
    ba_arr = np.frombuffer(ba, dtype=bool).reshape((4, 4, 4))
    ba_arr.setflags(write=False)
    d_ba = _mask_state_digest(ba_arr)
    ba[0] = 1
    assert _mask_state_digest(ba_arr) != d_ba

    ba2 = bytearray(64)
    mv_arr = np.frombuffer(memoryview(ba2), dtype=bool).reshape((4, 4, 4))
    mv_arr.setflags(write=False)
    d_mv = _mask_state_digest(mv_arr)
    ba2[5] = 1
    assert _mask_state_digest(mv_arr) != d_mv

    # 5. ctypes-backed read-only array
    c_buf = (ctypes.c_uint8 * 64)()
    c_arr = np.ctypeslib.as_array(c_buf).reshape((4, 4, 4)).view(bool)
    c_arr.setflags(write=False)
    d_ct = _mask_state_digest(c_arr)
    c_buf[17] = 1
    assert _mask_state_digest(c_arr) != d_ct


def test_state_digest_bijective_boundaries_and_noncanonical_bytes() -> None:
    c = _STATE_HASH_CHUNK_ELEMS
    lengths = (0, 1, 7, 8, 9, 15, 16, c - 1, c, c + 1, 2 * c, 2 * c + 3)

    for ln in lengths:
        zeros = np.zeros(ln, dtype=np.uint8)
        ones = np.ones(ln, dtype=np.uint8)
        dz = _mask_state_digest(zeros.view(bool))
        do = _mask_state_digest(ones.view(bool))
        if ln == 0:
            assert dz == do
            continue
        assert dz != do

        # Flip first, middle, tail, and last byte between 0, 1, 2, 3
        positions = sorted({0, ln // 2, max(0, ln - 8), max(0, ln - 2), ln - 1})
        for pos in positions:
            seen_digests = set()
            for val in (0, 1, 2, 3):
                probe = zeros.copy()
                probe[pos] = val
                seen_digests.add(_mask_state_digest(probe.view(bool)))
            assert len(seen_digests) == 4, f"collision at ln={ln}, pos={pos}"

            seen_ones = set()
            for val in (1, 0, 2, 3):
                probe = ones.copy()
                probe[pos] = val
                seen_ones.add(_mask_state_digest(probe.view(bool)))
            assert len(seen_ones) == 4, f"collision (ones) at ln={ln}, pos={pos}"

    # Pure-zero / mixed / pure-one / raw-byte run transition across chunks
    pat = np.zeros(5 * c + 5, dtype=np.uint8)
    pat[c : c + 100] = np.arange(100) % 2
    pat[2 * c : 3 * c] = 1
    pat[3 * c : 4 * c] = 0
    pat[4 * c + 10] = 2
    pat[5 * c + 4] = 1
    base_d = _mask_state_digest(pat.view(bool))
    for flip_idx in (0, c - 1, c, c + 1, 2 * c, 3 * c - 1, 3 * c, 4 * c + 10, 5 * c + 4):
        mut = pat.copy()
        mut[flip_idx] = 3 if mut[flip_idx] == 2 else (mut[flip_idx] ^ 1)
        assert _mask_state_digest(mut.view(bool)) != base_d

    # Voxel swap keeping count_nonzero identical
    a = np.zeros((16, 16, 16), dtype=bool)
    a[1, 2, 3] = True
    b = np.zeros((16, 16, 16), dtype=bool)
    b[1, 2, 4] = True
    assert _mask_state_digest(a) != _mask_state_digest(b)

    # Shape & dtype domain separation
    assert _mask_state_digest(np.zeros((2, 4, 8), dtype=bool)) != _mask_state_digest(
        np.zeros((4, 4, 4), dtype=bool)
    )
    assert _mask_state_digest(np.zeros((4, 4, 4), dtype=bool)) != _mask_state_digest(
        np.zeros((4, 4, 4), dtype=np.uint8)
    )

    # Equivalent KJI contents across C-contiguous and strided views match
    big = np.zeros((32, 32, 32), dtype=bool)
    big[::2, ::2, ::2] = a
    assert _mask_state_digest(big[::2, ::2, ::2]) == _mask_state_digest(a)

    # Non-contiguous 2D & Fortran & negative strides & multi-byte dtype fallback
    i32 = np.zeros((4, 5, 6), dtype=np.int32)
    di0 = _mask_state_digest(i32)
    i32[2, 3, 4] = 1
    assert _mask_state_digest(i32) != di0
    i32_nc = i32[:, ::2, :]
    di_nc = _mask_state_digest(i32_nc)
    i32[0, 0, 0] = 7
    assert _mask_state_digest(i32_nc) != di_nc
    arr_2d = np.zeros((10, 10), dtype=bool)
    arr_2d_nc = arr_2d[::2, ::2]
    d2 = _mask_state_digest(arr_2d_nc)
    arr_2d[4, 4] = True
    assert _mask_state_digest(arr_2d_nc) != d2


def test_batch_evaluator_invalidates_on_every_adversarial_mutation() -> None:
    imp_base = Implant((4.8, 4.8, 1.8), (4.8, 4.8, 4.2), 1.2)
    imp_hit = Implant((4.8, 4.8, 1.8), (4.8, 4.8, 4.4), 1.2)

    for mode in ("pre", "lazy", "fallback"):
        vol, arr = _make_vol_and_mask()
        roi = ((0, 0, 0), (1, 1, 1) if mode == "lazy" else (32, 32, 32))
        max_vox = 0 if mode == "fallback" else 2_000_000

        # 1. Single-bit ^= 1 mutation
        ev = BatchClearanceEvaluator(
            LabelMap(arr, vol.affine), vol, roi, structure_name="canal", max_edt_voxels=max_vox
        )
        assert ev.measure(imp_base, error_budget_mm=0.0)["collision"] is False
        arr[15, 16, 16] ^= True
        got = ev.measure(imp_hit, error_budget_mm=0.0)
        ref = clearance_to_structure(
            imp_hit, LabelMap(arr, vol.affine), vol, error_budget_mm=0.0, structure_name="canal"
        )
        assert got["collision"] is True and got["value_mm"] == 0.0
        assert got == ref

        # 2. Read-only view over writeable base
        vol2, arr2 = _make_vol_and_mask()
        rv = arr2.view()
        rv.setflags(write=False)
        ev_rv = BatchClearanceEvaluator(
            LabelMap(rv, vol2.affine), vol2, roi, structure_name="canal", max_edt_voxels=max_vox
        )
        assert ev_rv.measure(imp_base, error_budget_mm=0.0)["collision"] is False
        arr2[15, 16, 16] ^= True
        assert ev_rv.measure(imp_hit, error_budget_mm=0.0)["collision"] is True

        # 3. owndata=True read-only array toggled back to writeable
        vol3, arr3 = _make_vol_and_mask()
        arr3.setflags(write=False)
        ev_ro = BatchClearanceEvaluator(
            LabelMap(arr3, vol3.affine), vol3, roi, structure_name="canal", max_edt_voxels=max_vox
        )
        assert ev_ro.measure(imp_base, error_budget_mm=0.0)["collision"] is False
        arr3.setflags(write=True)
        arr3[15, 16, 16] ^= True
        arr3.setflags(write=False)
        assert ev_ro.measure(imp_hit, error_budget_mm=0.0)["collision"] is True

        # 4. Non-contiguous strided slice mutated through shared buffer
        vol4, _ = _make_vol_and_mask()
        big = np.zeros((64, 64, 64), dtype=bool)
        strided = big[::2, ::2, ::2]
        strided[20, 5:27, 5:27] = True
        ev_nc = BatchClearanceEvaluator(
            LabelMap(strided, vol4.affine), vol4, roi, structure_name="canal", max_edt_voxels=max_vox
        )
        assert ev_nc.measure(imp_base, error_budget_mm=0.0)["collision"] is False
        big[30, 32, 32] ^= True
        assert ev_nc.measure(imp_hit, error_budget_mm=0.0)["collision"] is True

        # 5. In-place fill(False) -> is_empty True, uses_batch_edt False, raises GeometryError
        arr.fill(False)
        assert ev.is_empty is True
        assert ev.uses_batch_edt is False
        with pytest.raises(GeometryError):
            ev.measure(imp_base, error_budget_mm=0.0)


def test_multithreaded_digest_is_race_free_and_retains_no_refs() -> None:
    errors: list[BaseException] = []
    shared_src = np.zeros((8, 8, 8), dtype=bool)
    shared_src[1, 2, 3] = True
    shared_raw = shared_src.tobytes(order="C")
    shared_imm = np.frombuffer(shared_raw, dtype=bool).reshape(shared_src.shape)
    exp_raw = hashlib.sha256(shared_raw).digest()
    exp_state = _mask_state_digest(shared_src)
    weak_shared = weakref.ref(shared_imm)

    def _worker(tid: int) -> None:
        try:
            for i in range(40):
                assert _mask_sha256_digest(shared_imm) == exp_raw
                assert _mask_state_digest(shared_imm) == exp_state
                local_b = bytes([1 if j == ((tid + i) % 32) else 0 for j in range(32)])
                local_arr = np.frombuffer(local_b, dtype=bool).reshape((2, 4, 4))
                assert _mask_sha256_digest(local_arr) == hashlib.sha256(local_b).digest()
                assert _mask_state_digest(local_arr) == _mask_state_digest(local_arr.copy())
                del local_arr, local_b
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert errors == []
    assert weak_shared() is shared_imm
    del shared_imm, shared_raw
    gc.collect()
    assert weak_shared() is None


def test_adversarial_mmap_memmap_array_ctypes_and_numpy_mutation_vectors() -> None:
    import array
    import mmap
    import os
    import tempfile
    import warnings
    from pathlib import Path

    # 1. mmap (read-write + setflags(write=False), ACCESS_READ + external fd write) and np.memmap
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "mask.bin"
        fp.write_bytes(b"\x00" * 64)
        with fp.open("r+b") as f:
            mm = mmap.mmap(f.fileno(), 64)
            mm_arr = np.frombuffer(mm, dtype=bool).reshape((4, 4, 4))
            mm_arr.setflags(write=False)
            d0 = _mask_state_digest(mm_arr)
            r0 = _mask_sha256_digest(mm_arr)
            mm[0] = 1
            assert _mask_state_digest(mm_arr) != d0
            assert _mask_sha256_digest(mm_arr) != r0
            del mm_arr
            mm.close()

        fp.write_bytes(b"\x00" * 64)
        with fp.open("r+b") as fw, fp.open("rb") as fr:
            mm_ro = mmap.mmap(fr.fileno(), 64, access=mmap.ACCESS_READ)
            ro_arr = np.frombuffer(mm_ro, dtype=bool).reshape((4, 4, 4))
            d0 = _mask_state_digest(ro_arr)
            fw.seek(7)
            fw.write(b"\x01")
            fw.flush()
            os.fsync(fw.fileno())
            assert bool(ro_arr.flat[7]) is True
            assert _mask_state_digest(ro_arr) != d0
            del ro_arr
            mm_ro.close()

        nmm = np.memmap(str(fp), dtype=bool, mode="r+", shape=(4, 4, 4))
        nmm[:] = False
        nmm.flush()
        nmm_view = nmm.view(np.ndarray)
        nmm_view.setflags(write=False)
        nmm_ro = np.memmap(str(fp), dtype=bool, mode="r", shape=(4, 4, 4))
        d_nmm = _mask_state_digest(nmm_view)
        nmm[1, 2, 3] = True
        nmm.flush()
        assert _mask_state_digest(nmm_view) != d_nmm
        assert _mask_state_digest(nmm_ro) == _mask_state_digest(nmm_view)
        del nmm, nmm_ro, nmm_view

    # 2. array.array, ctypes.create_string_buffer, ctypes.from_buffer(bytearray)
    aa = array.array("B", [0] * 64)
    aa_arr = np.frombuffer(aa, dtype=bool).reshape((4, 4, 4))
    aa_arr.setflags(write=False)
    d_aa = _mask_state_digest(aa_arr)
    aa[11] = 1
    assert _mask_state_digest(aa_arr) != d_aa

    cstr = ctypes.create_string_buffer(64)
    cstr_arr = np.frombuffer(cstr, dtype=bool).reshape((4, 4, 4))
    cstr_arr.setflags(write=False)
    d_cs = _mask_state_digest(cstr_arr)
    cstr[19] = b"\x01"
    assert _mask_state_digest(cstr_arr) != d_cs

    ba = bytearray(64)
    cba = (ctypes.c_uint8 * 64).from_buffer(ba)
    cba_arr = np.ctypeslib.as_array(cba).view(bool).reshape((4, 4, 4))
    cba_arr.setflags(write=False)
    d_cba = _mask_state_digest(cba_arr)
    ba[23] = 1
    assert _mask_state_digest(cba_arr) != d_cba

    # 3. Multi-hop _TruncatedSinusMask read-only view & broadcast_to over writeable base
    base = np.zeros((16, 16, 16), dtype=bool)
    mh = base.view()
    mh.setflags(write=False)
    mh = mh[::2, ::2, ::2]
    mh.setflags(write=False)
    mh = mh.transpose((2, 1, 0))
    mh.setflags(write=False)
    mh = mh.view(_TruncatedSinusMask)
    mh.setflags(write=False)
    d_mh = _mask_state_digest(mh)
    base[0, 0, 0] = True
    assert _mask_state_digest(mh) != d_mh

    w1 = np.zeros((16,), dtype=bool)
    bc_w = np.broadcast_to(w1, (4, 16))
    d_bc = _mask_state_digest(bc_w)
    w1[5] = True
    assert _mask_state_digest(bc_w) != d_bc

    # 4. as_strided(writeable=True) cannot mutate bytes; __setstate__ still produces distinct digest
    rb = bytes(64)
    imm = np.frombuffer(rb, dtype=bool).reshape((4, 4, 4))
    strided_ro = np.lib.stride_tricks.as_strided(
        imm, shape=imm.shape, strides=imm.strides, writeable=True
    )
    assert strided_ro.flags.writeable is False
    with pytest.raises(ValueError):
        strided_ro[0, 0, 0] = True
    d_imm = _mask_state_digest(imm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        imm.resize((8, 8))
    assert _mask_state_digest(imm) != d_imm
    imm.__setstate__((1, (4, 4, 4), np.dtype(bool), False, b"\x01" * 64))
    assert _mask_state_digest(imm) != d_imm

    # 5. Unaligned bytes-backed offsets (0..7)
    raw_unaligned = bytes([i % 2 for i in range(200)])
    for off in range(8):
        ua = np.ndarray((128,), dtype=bool, buffer=raw_unaligned, offset=off)
        assert _mask_sha256_digest(ua) == hashlib.sha256(ua.tobytes(order="C")).digest()
        assert _mask_state_digest(ua) == _mask_state_digest(ua.copy())

    # 6. 0-size, 0-d, 1-element (including evaluator True -> False -> True), sinus & non-canon bool
    assert _mask_state_digest(np.zeros((0,), dtype=bool)) != _mask_state_digest(
        np.zeros((0, 1), dtype=bool)
    )
    assert _mask_state_digest(np.zeros((0, 4, 4), dtype=bool)) != _mask_state_digest(
        np.zeros((4, 0, 4), dtype=bool)
    )
    assert _mask_state_digest(np.array(False, dtype=bool)) != _mask_state_digest(
        np.array(True, dtype=bool)
    )
    assert _mask_state_digest(np.array([False], dtype=bool)) != _mask_state_digest(
        np.array([0], dtype=np.uint8)
    )
    vol1 = Volume(
        np.zeros((1, 1, 1), dtype=np.float32),
        np.diag([1.0, 1.0, 1.0, 1.0]),
        (1.0, 1.0, 1.0),
        "SYN-1",
    )
    m1 = np.array([[[True]]], dtype=bool)
    ev1 = BatchClearanceEvaluator(
        LabelMap(m1, vol1.affine), vol1, ((0, 0, 0), (1, 1, 1)), structure_name="canal"
    )
    assert ev1.is_empty is False
    m1[0, 0, 0] = False
    assert ev1.is_empty is True and ev1.uses_batch_edt is False
    m1[0, 0, 0] = True
    assert ev1.is_empty is False

    vol, _ = _make_vol_and_mask()
    imp_base = Implant((4.8, 4.8, 1.8), (4.8, 4.8, 4.2), 1.2)
    imp_hit = Implant((4.8, 4.8, 1.8), (4.8, 4.8, 4.4), 1.2)
    sinus_base = np.zeros((32, 32, 32), dtype=bool)
    sinus_base[0, 5:27, 5:27] = True
    sinus_base[20, 5:27, 5:27] = True
    sinus_rv = sinus_base.view()
    sinus_rv.setflags(write=False)
    ev_s = BatchClearanceEvaluator(
        LabelMap(sinus_rv, vol.affine), vol, ((0, 0, 0), (32, 32, 32)), structure_name="sinus"
    )
    with pytest.raises(GeometryError):
        ev_s.measure(imp_base, error_budget_mm=0.0)
    sinus_base[12, 16, 16] = True
    assert ev_s.measure(imp_hit, error_budget_mm=0.0)["collision"] is True

    m_u8 = np.zeros((32, 32, 32), dtype=np.uint8)
    m_u8[20, 5:27, 5:27] = 1
    ev_nc = BatchClearanceEvaluator(
        LabelMap(m_u8.view(bool), vol.affine),
        vol,
        ((0, 0, 0), (32, 32, 32)),
        structure_name="canal",
    )
    assert ev_nc.measure(imp_base, error_budget_mm=0.0)["collision"] is False
    m_u8[15, 16, 16] = 2
    assert ev_nc.measure(imp_hit, error_budget_mm=0.0)["collision"] is True

    del imm, strided_ro, rb, ua, raw_unaligned
    gc.collect()


def test_structured_subarray_dtype_separation_and_slab_layout_invariance() -> None:

    # Structured & subarray dtypes that share identical dtype.str ('|V1', '|V2', '|V4')
    dt_cases = [
        np.dtype([("a", "u1")]),
        np.dtype([("b", "u1")]),
        np.dtype("V1"),
        np.dtype([("xương", "u1")]),
    ]
    assert len({_mask_state_digest(np.zeros((4,), dtype=dt)) for dt in dt_cases}) == len(dt_cases)

    dt_f4 = [np.dtype([("a", "<f4")]), np.dtype([("b", ">f4")]), np.dtype("V4")]
    assert len({_mask_state_digest(np.zeros((4,), dtype=dt)) for dt in dt_f4}) == len(dt_f4)

    dt_align = [
        np.dtype([("a", "u1"), ("b", "<u4")], align=True),
        np.dtype([("a", "u1"), ("b", "<u4")], align=False),
    ]
    assert _mask_state_digest(np.zeros((2,), dtype=dt_align[0])) != _mask_state_digest(
        np.zeros((2,), dtype=dt_align[1])
    )

    dt_sub = [np.dtype(("u1", (2,))), np.dtype(("u1", (2, 1)))]
    assert _mask_state_digest(np.zeros((2,), dtype=dt_sub[0])) != _mask_state_digest(
        np.zeros((2,), dtype=dt_sub[1])
    )

    # Large 3D mask whose slab element count is NOT divisible by _STATE_HASH_CHUNK_ELEMS
    m = np.zeros((200, 120, 120), dtype=bool)
    m[0, 1, 2] = True
    m[69, 0, 0] = True
    m[137, 119, 119] = True
    m[198, 60, 60] = True
    m_f = np.asfortranarray(m)
    m_rev = m[::-1, ::-1, ::-1]
    assert not m_f.flags.c_contiguous
    assert not m_rev.flags.c_contiguous
    assert _mask_state_digest(m) == _mask_state_digest(m_f)
    assert _mask_state_digest(m_rev) == _mask_state_digest(np.ascontiguousarray(m_rev))


def test_concurrent_shape_aba_flip_cannot_poison_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import warnings

    rb = bytes([1 if i < 4 else 0 for i in range(16)])
    aba = np.frombuffer(rb, dtype=bool).reshape((2, 2, 4))
    exp_224 = _mask_state_digest(aba.copy())
    exp_422 = _mask_state_digest(aba.copy().reshape((4, 2, 2)))
    exp_raw = hashlib.sha256(rb).digest()

    orig_sha256 = hashlib.sha256
    flipped = [False]

    class _FlipHash:
        def __init__(self, inner) -> None:
            self._inner = inner

        def update(self, data) -> None:
            if not flipped[0]:
                flipped[0] = True
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    aba.shape = (4, 2, 2)
            self._inner.update(data)

        def digest(self) -> bytes:
            d = self._inner.digest()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                aba.shape = (2, 2, 4)
            return d

    monkeypatch.setattr(batch_mod.hashlib, "sha256", lambda *a, **kw: _FlipHash(orig_sha256(*a, **kw)))

    got_state = _mask_state_digest(aba)
    assert got_state == exp_224
    assert got_state != exp_422
    assert aba.shape == (2, 2, 4)
    assert _mask_state_digest(aba) == exp_224

    flipped[0] = False
    got_raw = _mask_sha256_digest(aba)
    assert got_raw == exp_raw
    assert aba.shape == (2, 2, 4)
    assert _mask_sha256_digest(aba) == exp_raw

