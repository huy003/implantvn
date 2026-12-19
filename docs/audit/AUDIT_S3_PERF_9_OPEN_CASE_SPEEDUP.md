# S3-PERF-9 Open Case Speedup — Independent Audit

**Audit target:** `8b0709219eb13f1514e7df2270301b090993a771`  
**Base:** `95853c4b`  
**Verdict:** **PASS — P0: 0, P1: 0**. Evidence limitations are recorded as P2 below.

## Scope and change set

- `HEAD` is exactly the requested commit. The working tree was clean before writing this report.
- `95853c4b..HEAD` changes exactly `ivn/mesh_io.py`, `slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py`, and `tests/test_s3_perf_9_open_case_speedup.py`.
- No changes are present in `main_shell.py` or `tests/contracts/*`; `git diff --check 95853c4b..HEAD` is clean.
- The three files parse with Python 3.9 grammar (`feature_version=(3, 9)`). The focused suite's AST check passed. No bare `except:` occurs in the changed implementation or test files.

## Correctness and guard review

- STL deduplication preserves the prior `np.unique(..., axis=0, return_inverse=True)` result order and face indices after signed-zero normalization. The focused tests compare output vertex bits and faces for float32 and float64, covering positive/negative zero, subnormals, extreme finite values, endian variants, non-contiguous/read-only arrays, and embedded/trailing NUL bytes in sort keys.
- The malformed STL probes reject empty/zero-triangle, truncated, trailing-byte, malformed ASCII/UTF-8, and NaN/Inf/sNaN inputs. The binary writer's symlink-target rejection is also covered.
- Upsampling and downsampling parity checks compare masks and float32 voxel bits directly against SciPy references. The adversarial cases cover non-integer resize ratios, ties, non-contiguous and big-endian inputs, bad boolean bytes, and invalid target shapes. The no-copy mask comparison detects changes at every repeated voxel offset.
- Diff review found no removal or relaxation of case identity/UID, case key, voxel shape/spacing, `dataset_name`, inference-profile, SHA-256, symlink/junction, or reparse-point checks. The fast legacy path hashes the opened `arrays.npz` handle and reuses that verified handle; leaf bundle files are checked for links/reparse points and regular-file type before reading. Existing cache validation remains in `_legacy_cache` / `_load_from_cache`.

## Verification run

Command (sequential; no xdist):

```text
PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts='' -q tests/test_s3_perf_9_open_case_speedup.py tests/test_audit_v205.py tests/test_s3_ai_1_weights_offline.py tests/test_s3_ai_2_oom_ladder_and_progress.py
163 passed, 2 skipped in 6.53s
```

```text
/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py
OK: 0 portability violations found.
```

## Findings and limits

- **P2-1 — real bundle checks skipped locally.** The two parametrized live-bundle checks skip when local `real_lower` / `real_upper` bundles are absent. Therefore this audit verifies synthetic and tamper probes, not execution on the two local sample bundles or in PythonSlicer.
- **P2-2 — claimed speedup ranges are not asserted by this suite.** The synthetic performance test asserts only that deduplication and upsample-plus-match are faster than their references. It does not verify the stated 3.4x–5.5x open-case or 4.6x–7.4x STL-load ranges; no per-run ratio evidence was emitted by the requested command. Those figures remain unverified in this audit.

**Counts:** P0: 0 · P1: 0 · P2: 2 · P3: 0. This is a code/test audit on the specified host; it is not clinical validation.
