# AUDIT — S3-PERF-13-MASK-SHA256-CACHE-SPEEDUP (Step 5, independent cross-ecosystem)

## R2 DELTA RE-AUDIT (`504decde...1eaae3b9`), 2026-12-19: **PASS** — P0 = 0 · P1 = 0 · P2 = 0 · P3 = 4

**Delta scope:** only `ivn/geom/batch.py` and `tests/test_s3_perf_13_mask_sha256_cache.py` changed (+132/−291). Both parse as Py3.9 AST. `check_windows_readiness.py --strict` still reports 0 findings. The auditor made no source or test edits; the only untracked file is this report.

**Code delta (read line by line):**
- The whole bytes-backed cache is gone: `_is_strictly_immutable_array`, `_immutable_snapshot`, the lookup/store helpers, `_CACHE_LOCK`, both cache dicts, and the `threading`/`weakref` imports.
- Both digest functions now do a zero-copy `mask.view(np.ndarray)` header snapshot and rehash every byte on every call. There is no cross-call state left, so the R1 ABA, TOCTOU and lifetime attack surface no longer exists.
- The run+bitpack encoder (`_feed_u8_chunks` / `_feed_contig_u8_bijective`) is unchanged, so the R1 injectivity fuzz (17,100 encodings, 0 failures) still applies.
- `shape` and `dtype` are captured locally once, so the header and payload read from the same snapshot.
- No ivn/tests/scripts references to the removed symbols remain. The only hits are in the new test's `hasattr`-absence assertions.

**P1-1 (R1) is CLOSED, checked three ways on PythonSlicer 3.9.10 / numpy 1.26.4:**
1. My R1 exploit probe on HEAD `1eaae3b9`: in pre, lazy and fallback modes the evaluator returns `collision=True 0.0`, identical to a fresh `clearance_to_structure`. The state digest changes and the raw SHA equals `sha256(tobytes)` (R1 result was `False 1.002`, MISMATCH).
2. The new regression test `test_numpy126_bytes_data_setter_writable_view_cannot_poison_evaluator` passes on HEAD. Run against the R1 `504decde` `ivn/` tree (from a temp `git archive` extract) it **FAILS**, so it is a real regression guard.
3. On the real bundles (`real_lower` and `real_upper`, 10 masks), the raw SHA-256 matches exactly and the C and F layouts give the same state digest. No cache attributes remain in the module.

**Tests (`-o addopts=""`, no `-n`), `tests/test_s3_perf_13_mask_sha256_cache.py`:**

| Runtime | Result |
|---|---|
| `.venv` Py3.14.6 / numpy 2.5.5 | 12 passed, 1 skipped (the numpy-1.26-only test, skipped correctly) |
| PythonSlicer Py3.9.10 / numpy 1.26.4 | 13 passed |

**Remaining P3 (non-blocking for code; P3-1 blocks the merge step):**
- **P3-1 (open):** `check_wp_gate.py --wp S3-PERF-13` still fails because `outputs/agent_mailbox/to_claude/S3-PERF-13_DONE.md` is missing. The Lead must not merge until the gate passes.
- **P3-2 (open, process):** the prescribed glob `tests/test_geom*.py` matches nothing. Use `tests/geom/` plus explicit paths.
- **P3-3 (open):** for `O` dtype the digest hashes PyObject pointers, and `M8`/`m8` raise `ValueError`. Unreachable because the evaluator enforces bool.
- **P3-4 (new, nit):** `test_bijective_chunked_digest_faster_than_raw_sha256` asserts a single wall-clock sample `t_fast < t_raw`. This could flake on loaded CI. Suggest a median of several runs or a `perf`-marked opt-in test. The real-bundle margin is ≥6.6×, so a flake is unlikely but possible.

**R2 verdict: PASS** for code and algorithm; merge needs the P3-1 gate DONE file. The R1 sections below are kept as the historical record.

---

# R1 (historical, superseded by R2 above)

- Auditor: Claude Opus 5.5 (High, max5x), independent session, READ-ONLY on src/test/config
- Range: `353d5d11...504decde` (worktree `AUDIT-S3-PERF-13`, HEAD `504decde`)
- Date: 2026-12-19
- Runtimes: `.venv` Python 3.14.6 / numpy 2.5.5; **PythonSlicer 3.9.10 / numpy 1.26.4** (production)

## VERDICT: **HOLD** — P0 = 0 · P1 = 1 · P2 = 0 · P3 = 3

The run+bitpack state digest itself is correct. It is injective, layout-invariant, bit-exact on real_lower and real_upper, and 13.3× faster. The HOLD is for one thing only. On the production runtime (numpy 1.26.4), the immutable-object cache can be poisoned through a writable sibling view. This makes `BatchClearanceEvaluator` miss a real collision, and the base commit detected the same collision. The fix is small (see P1).

---

## 1. Scope & governance

| Check | Result |
|---|---|
| Changed files | `ivn/geom/batch.py` (+293/−11), `tests/test_s3_perf_13_mask_sha256_cache.py` (+823, new). Nothing else. PASS |
| `tests/contracts/*` | 0 edits. PASS |
| Binary files | 0. PASS |
| CS-2 / PHI / F06 / ReviewGraph gates | No gate code touched. The empty-mask fail-closed (`measure` raises on empty) is intact. PASS, but see P1: the change-detection safety property is weakened on numpy 1.26 |
| Py3.9 AST (`ast.parse(..., feature_version=(3, 9))`) | Both files OK. Runtime PEP 585 subscripts (`tuple[...]`, `weakref.ReferenceType[...]`) import fine on 3.9.10. PASS |
| `scripts/check_windows_readiness.py --strict` | `371 files, 0 findings (strict)`. PASS |
| `scripts/check_wp_gate.py --wp S3-PERF-13[-MASK-SHA256-CACHE-SPEEDUP]` | **FAIL**: missing `outputs/agent_mailbox/to_claude/S3-PERF-13*_DONE.md` (P3-1) |

## 2. Adversarial math & security audit

### 2.1 Raw SHA-256 parity (`_mask_sha256_digest`)
- 190 cases on both runtimes, 0 mismatches against `hashlib.sha256(np.ascontiguousarray(v).tobytes())`. Each case was run twice, cold and cached.
- dtypes covered: bool, u1/u2/u4/u8, i1/i2/i4/i8, f2/f4/f8, `>i4`, `<i4`, `>f8`, `S3`, `U2`, a structured `[(a,<u2),(b,>f4)]`, and a subarray `[(a,u1,(3,))]`.
- Layouts covered: C, F, negative stride, transposed, sliced, broadcast with zero stride, 0-D, empty, bytes-backed, and 2-D non-contiguous.
- `M8`/`m8` raise `ValueError` (buffer protocol), and `O` hashes pointer values. This is not reachable through the evaluator because bool is enforced (P3-3).

### 2.2 State digest bijectivity (`_mask_state_digest`)
- I wrote an independent decoder. It records the `update()` stream via a monkeypatched `hashlib` and parses it: header, tags `\x00/\x01` with u64 run, `\x02` with u32 length + packbits, `\x03` with u32 length + raw bytes, `\x04` raw.
- **17,100 encodings, 1,535 distinct states, 0 failures on both runtimes.** Every stream decodes back to exactly (shape, dtype signature, logical C-order bytes). That gives injectivity, and the token grammar is prefix-free.
- Fuzz grid:
  - chunk size ∈ {8, 9, 13, 64, 65536}
  - forced slab step ∈ {default, 1, 2, 3}, which exercises the cross-slab `pending` alignment
  - 11 shapes, including empty, 0-D and odd sizes
  - 5 content kinds, including non-canonical bool bytes 2..255
  - dtypes bool/u1/i1
  - layouts C, F, negative stride, strided, transposed, bytes-backed
- All layouts give the same digest (layout invariance holds).
- Domain separation: the probe found no collision between distinct states. Examples tested: `u8(4)`/`bool(4)`/`i8(4)`/`S1`/`V1`, `(2,2)` vs `(4,1)`, `<u2` vs `>u2`, `rec(a:u1,b:u1)` vs `rec(x:u2)` vs `rec(a:i1,b:u1)` vs subarray (all share `|V2`), and empty `(0,4)` vs `(4,0)` vs `(0,)`. The only equal pair was `u16` and `<u2`, which are the same dtype on little-endian, so this is not a collision.

### 2.3 Cache poisoning / ABA / lifetime
| Vector | Result |
|---|---|
| `id()` reuse after GC | Safe. Lookup requires `ref() is arr` plus an exact (shape, strides, dtype signature, data pointer) match. The weakref callback evicts the entry |
| `setflags(write=True)` on a bytes-backed array | Refused on numpy 2.5.5 and 1.26.4 (`ValueError`) |
| RO view over a writeable base, memoryview/bytearray/mmap/memmap/ctypes/`array.array`, `as_strided(writeable=True)`, pickle (owndata), subclasses other than `_TruncatedSinusMask` | Rejected by `_is_strictly_immutable_array` (exact-type plus full `.base` chain check) |
| Shape, strides or dtype reinterpretation; concurrent shape ABA | Safe. Meta and digest are computed from one zero-copy snapshot header |
| Bound / threads | 8 threads × 1,500 iterations with cyclic `_TruncatedSinusMask` objects, `gc.set_threshold(5,2,2)` and random `gc.collect()`: 0 errors, max cache length 64, final length 0 after GC. PASS |
| **numpy 1.26 `ndarray.data` setter + writable sibling** | **POISONED (P1-1)** |

## 3. Findings

### P1-1 — Immutable cache poisoned on numpy 1.26.4 (PythonSlicer): a missed collision regression
**File:** `ivn/geom/batch.py:76-98` (`_is_strictly_immutable_array`), with the cache use at lines 266-273 and 318-320.

**Root cause:** the code assumes a bytes-backed array can never be made writeable again. numpy 1.26.4 breaks that assumption. Assigning `arr.data = <bytes>` only emits a DeprecationWarning, and it leaves the array with **`WRITEABLE=True` while `.base` is a `bytes` object**. That lets an attacker:
1. take a writable sibling `w = arr.view()`;
2. call `arr.setflags(write=False)`. The predicate now returns `True`, so the digest gets cached;
3. write through `w`, which mutates the "immutable" `bytes` in place;
4. get the stale cached digest back for every later call.

numpy 2.x removed the `data` setter (`AttributeError`), so `.venv` is not affected. The production runtime is.

**Proof:** a PythonSlicer 3.9.10 run (no files left behind), using the same fixture as `test_batch_evaluator_invalidates_on_every_adversarial_mutation`:
```
HEAD 504decde : pre      evaluator collision=False 1.002 | fresh reference collision=True 0.0 | MISMATCH
                lazy/fallback: ok
BASE 353d5d11 : pre/lazy/fallback: collision=True 0.0  (all ok)
```
Both `_mask_state_digest` and `_mask_sha256_digest` return the stale value. A real 0.0 mm collision is reported as 1.002 mm with no collision. The base commit detected this case unconditionally.

**Reachability:** only through deliberate use of a deprecated unsafe API on a bytes-backed mask. No organic pipeline path exists: `seg_runner.py:2700` does `.copy()`, and npz/Slicer masks are owndata and writeable. It is still a regression of a safety-relevant invariant, and it is exactly the "writable sibling / writeable base" class the WP claims to close.

**Fix (pick one):**
- (a) **Recommended:** remove the immutable-object cache. Its production hit rate is 0, because the measured 13× gain comes entirely from the run+bitpack encoder.
- (b) Enable the cache only when `np.lib.NumpyVersion(np.__version__) >= "2.0.0"`. This is equivalent to (a) on PythonSlicer.

Either way, add a regression test for the data-setter plus sibling vector (`skipif` when `ndarray.data` is not settable), and correct the docstring claim "un-toggleably read-only".

### P3-1 — WP gate FAIL (governance)
`check_wp_gate.py --wp S3-PERF-13` fails with a missing `*_DONE.md` in `outputs/agent_mailbox/to_claude/`. The Lead must not merge until it exists.

### P3-2 — The prescribed test command globs nothing
`tests/test_geom*.py` matches no file: zsh reports `no matches found` and the run exits without testing. The geometry suites live in `tests/geom/` and `tests/test_*geom*`. Future gate commands should use explicit paths (list in §4).

### P3-3 — Non-buffer and object dtypes in the digests
`O` dtype hashes PyObject pointers, so it is not content-based. `M8`/`m8` raise `ValueError`. This is unreachable because `LabelMap` and the evaluator enforce bool. Either document it or fail closed on `dtype.hasobject` / non-buffer kinds.

### Pre-existing (not counted, not caused by this WP)
`tests/test_v2_174_..._hotfix.py::test_p1_05_real_segmentation_rejects_duplicate_keys_and_nonfinite_json_constants` fails with `TypeError: 'NoneType' object is not subscriptable`. It fails identically on base `353d5d11` under both runtimes (checked from a temp `git archive` extract).

## 4. Dual-runtime pytest (`-o addopts=""`, no `-n`)
Suites run:
- `tests/test_s3_perf_13_mask_sha256_cache.py`
- `tests/geom/`
- `tests/test_a1128_safety_hardening.py`
- `tests/test_planner.py`
- `tests/test_planner_equivalence.py`
- `tests/test_v2_170_*`, `test_v2_174_*`, `test_v2_205_geom_p2_hardening.py`, `test_wave19_geom_*`, `test_wave20_geom_*`, `test_wave20_p2_geom_hardening.py`, `test_v2_154_*`, `test_v2_52_*`, `test_v2_80_*`

| Runtime | Result |
|---|---|
| `.venv` Py3.14.6 / numpy 2.5.5 | 555 passed, 1 failed (pre-existing `test_p1_05`), 434 s |
| PythonSlicer Py3.9.10 / numpy 1.26.4 | 555 passed, 1 failed (same pre-existing), 520 s |

All 11 tests of the new S3-PERF-13 file pass on both runtimes.

## 5. Real-bundle benchmark (PythonSlicer 3.9.10, UTF-8, median of 5)
The baseline is a verbatim reproduction of the base `353d5d11` digest. Results for all 10 masks:
- raw SHA-256 matches exactly;
- the state stream decodes bit-exactly;
- the F-order layout gives the same digest;
- a single-voxel flip is detected.

| Case | Mask | Shape | C old→new (ms) | × | F old→new (ms) | × |
|---|---|---|---|---|---|---|
| real_lower | maxilla_skull | 450×550×550 | 596→64 | 9.3 | 1240→762 | 1.6 |
| real_lower | mandible | 450×550×550 | 662→77 | 8.6 | 1472→836 | 1.8 |
| real_lower | upper_teeth | 450×550×550 | 605→34 | 17.7 | 1465→781 | 1.9 |
| real_lower | lower_teeth | 450×550×550 | 823→47 | 17.6 | 1568→791 | 2.0 |
| real_lower | mandibular_canal | 450×550×550 | 826→28 | 29.6 | 1251→780 | 1.6 |
| real_upper | maxilla_skull | 262×394×394 | 203→29 | 7.1 | 349→167 | 2.1 |
| real_upper | mandible | 262×394×394 | 157→24 | 6.6 | 289→141 | 2.1 |
| real_upper | upper_teeth | 262×394×394 | 154→10 | 15.1 | 291→125 | 2.3 |
| real_upper | lower_teeth | 262×394×394 | 241→12 | 19.5 | 305→146 | 2.1 |
| real_upper | mandibular_canal | 262×394×394 | 174→10 | 16.8 | 324→147 | 2.2 |
| **Total (C)** | | | **4441→335** | **13.3** | | |

The claimed "~6–21×" is confirmed and slightly understated: 6.6–29.6× on C-contiguous real masks.

## 6. Four-archive clean-room check
- `opensource/`: the only hits are plain `hashlib.sha256(raw)` file checksums (`dentistry-implant-planner/worker/volume_pack.py:130`, `SlicerAutomatedDentalTools/AutoMatrix/AutoMatrix.py:106-122`). No OSS repo has in-memory mask change detection to compare against. The WP's raw-SHA path is semantically identical to them.
- `blue/x/kb/`: `K8_segmentation_dossier.md:12,128` only mentions the SHA-256 seg cache. It states BSP's model/cache mechanism "không cần sao chép" ("no need to copy"). No BSR algorithm governs this path.
- `parity_audit/ALGORITHM_TRANSFER_MATRIX.csv` (88 rows): no row covers mask digest or EDT-cache invalidation.
- `docs/research/R-02..R-33` and `docs/PARITY_BACKLOG.md`: no digest-related constraint. SHA-256 mentions are provenance hashes only (e.g. R-20).

This is internal performance infrastructure, with no BSR parity obligation and no `[CXM]` debt.

## 7. Re-audit criteria for PASS
1. Close P1-1 with (a) or (b), plus a regression test that fails on HEAD `504decde` under PythonSlicer/numpy 1.26.4.
2. Add the `S3-PERF-13*_DONE.md` so `check_wp_gate.py` passes.
3. Re-run the §4 suites on both runtimes (only the pre-existing `test_p1_05` may fail) and the §5 benchmark.
