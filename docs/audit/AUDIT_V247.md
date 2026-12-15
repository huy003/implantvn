VERDICT: PASS (0 P0, 0 P1, 0 P2)

# AUDIT-V247: Independent Cross-Brand Audit of WP V2-47 (`team/V2-47`)

- **Auditor:** Gemini 4 Neon Extra (independent cross-brand audit of OpenAI Codex `codex5`)
- **Date:** 2026-12-15
- **Worktree / Branch:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V247` (`team/AUDIT-V247` from `team/V2-47`)
- **Reviewed Commit:** `7ac91380addecf4d71de8067b7301c58e76a07a9` (`base: 112f7aaeb872a5d25deb2d16d2ed3e3c4d8741e4`)
- **Mergeability vs `main` (`2c8a3a470a758eaa18b6b0988effee9adc12f6fc`):** Clean (`git merge-tree main team/V2-47` → `a65d13bd2be290a1a53d62903b63b631bef15974`)
- **Audit Scope:** Strictly `112f7aa..HEAD`; zero product or test files edited by the auditor (only `docs/audit/AUDIT_V247.md` added).
- **Verification Level:** Technical verification on macOS ARM64 (`.venv` Python 3.14.6, `PythonSlicer` 3.9.10, `Slicer 5.8.1` Qt/MRML headless on `real_lower` & `real_upper`, plus hostile counterexample probes). **Not** yet run on Windows workstation; **not** clinically validated.
- **`import ivn` Resolution:** Verified pointing strictly to `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V247/ivn/__init__.py` in `.venv`, `PythonSlicer`, and `Slicer 5.8.1`.

## 1. Diff Scope & Contract Integrity (`112f7aa..HEAD`)

5 files changed (`+194 / -8` lines):
- `ivn/guide_pipeline.py` (`+16 / -3`)
- `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py` (`+13 / -4`)
- `tests/test_audit_v204.py` (`-1` line ONLY)
- `tests/test_v2_47_safety_flipped_axis_and_dispose.py` (`+145`)
- `outputs/agent_mailbox/to_claude/V2-47_DONE.md` (`+20`)

### `tests/test_audit_v204.py` Integrity Check
Verified exact diff — ONLY the `@pytest.mark.xfail(strict=True, ...)` decorator on `test_one_reversed_implant_among_several_is_flagged` was removed, with zero assertion weakening or body edits:
```diff
diff --git a/tests/test_audit_v204.py b/tests/test_audit_v204.py
index 37d4372..88d6e78 100644
--- a/tests/test_audit_v204.py
+++ b/tests/test_audit_v204.py
@@ -177,7 +177,6 @@ def test_unusable_jaw_label_is_unknown_and_never_defaults_to_upper(label, monkey
     assert bundle.pathway == label
 
 
-@pytest.mark.xfail(strict=True, reason="AUDIT-V204 P2-1: PCA check uses any() so one valid axis hides a reversed one")
 def test_one_reversed_implant_among_several_is_flagged():
     teeth = np.array([(x, y, 0.) for x in range(40) for y in range(30)])
     check = gp.check_jaw_orientation("upper", [[0., 0., 1.]] * 3 + [[0., 0., -1.]], teeth_points_lps=teeth)
```

## 2. Findings Summary

- **P0:** 0
- **P1:** 0
- **P2:** 0

### Non-Blocking Notes
1. **OSS citation line range in `V2-47_DONE.md`:** References `SlicerAutomatedDentalTools/Visor/SADTCore/SADTCoreLib/worker.py:42–139`; the file on disk has 130 lines (actual relevant implementation spans lines 42–130). All referenced BSR/OSS files and design patterns are genuine and verified.
2. **Exact half-space boundary (`< 0.` / `> 0.`):** `check_jaw_orientation` uses `not np.all(axes @ normal < 0.)` and `run_guide_pipeline` uses `not np.dot(placement.axis_lps, footprint.insertion_axis_lps) > 0.` (both fail-closed for `0.0` and `NaN`, matching `check_common_insertion_path` and `insertion_direction_sign_check`). Note that floating-point rounding of ~`-5.55e-17` on cross-product constructions represents a vector strictly inside the apical half-space by ~`3e-15°`; any vector with `dot >= 0.0` is flagged `WARNING`, and `run_guide_pipeline` additionally enforces per-sleeve LPS `z` sign and insertion dot checks.
3. **Platform & clinical scope:** Verified on macOS only; Windows workstation testing and clinical validation remain pending (as declared in `V2-47_DONE.md`).

## 3. Technical Review & Hostile Counterexample Probes

### 3.1. `AUDIT-V204 P2-1` — Per-Implant Axis & Insertion Direction Enforcement (`ivn/guide_pipeline.py`)
- **PCA check (`check_jaw_orientation`, line 194):** Replaced `if len(axes) and not np.any(axes @ normal < 0.):` with `if not np.all(axes @ normal < 0.):`. Any single reversed or perpendicular implant (`dot >= 0`) among valid neighbours now triggers `WARNING` while retaining the declared `jaw`, preserving empty-axes model fallback (`np.all(empty) == True`) and the BSR `140275540` aggregate `[0.3, 0.7]` tie-break when `teeth_points_lps is None`.
- **Per-sleeve LPS `z` sign gate (`run_guide_pipeline.recheck`, lines 589–593):** Checks `insertion.insertion_direction_sign_check(placement.axis_lps, orientation.jaw)` on every sleeve before `check_sleeve_model` and again at final export/`export_guide_preview`. Blocks reversed/horizontal sleeves even without PCA (`teeth_points_lps=None`) or when a tilted occlusal plane makes `axis @ normal < 0` while LPS `z` has the wrong jaw sign (`z = 0`, `+0.05` in mandible, `-0.05` in maxilla).
- **Per-sleeve selected insertion direction gate (`run_guide_pipeline`, lines 622–625):** Runs after `insertion_search` resolves `footprint` and before `build_guide_with_windows`, rejecting any sleeve with `not np.dot(placement.axis_lps, footprint.insertion_axis_lps) > 0.` (catches negative, exact zero, and `NaN` dot products).
- **G1–G3 & sleeve clearance gates:** Unchanged and confirmed intact (`COLLISION`/`CONTACT`/`UNKNOWN` and baseline valid mesh build).

**Hostile probes executed (all PASS):**
- **576 adversarial multi-implant PCA cases:** 1, 2, 4, 6 implant plans across `upper` and `lower`; flat and 3 tilted occlusal planes (`20°`, `36.87°`, `50°` + translations up to ±200 mm); both `(N, 3)` vectors and `(N, 4, 4)` rigid poses; flipping first/middle/last implant with exact flip, perpendicular (`dot >= 0`), `+1e-9`, and `+0.05` normal projections; plus empty-axes, `NaN`, and zero-vector checks.
- **36 non-PCA fallback pipeline cases (`teeth_points_lps=None`, `model_jaw=jaw`):** 1, 2, 4, 6 sleeves across `upper` & `lower`, both `prepare_only=True/False`, verifying `GuidePipelineError` BEFORE `check_sleeve_model` and zero output directory created.
- **18 boundary `z` pipeline cases:** `z ∈ {0.0, ±1e-9, ±0.05, ±0.1}` across `lower`/`upper`, single & 4-implant plans, plus a `53.13°`-tilted lower occlusal plane where `axis @ normal < 0` yet `z = +0.05`.
- **24 custom vs `InsertionSearch` dot-product cases:** Negative (`-0.28`, barely negative) and exact `0.0` dot products for `upper`/`lower`, single & 4-sleeve plans, verifying `GuidePipelineError` BEFORE `build_guide_with_windows`.
- **Real demo bundle PCA check:** `real_lower` and `real_upper` teeth point clouds from `IMPLANTVN_DEMO_BUNDLE_DIR` — flipping 1/1, 1/2, 1/4, or 1/6 implants consistently yields `WARNING` without altering declared `jaw`.

### 3.2. `AUDIT-V224 P2-1` — Serialized Shared Worker Across Panel Lifetimes (`multi_implant_step.py`)
- **Shared single worker (`_ASSESSMENTS`, line 230):** Module-level `ThreadPoolExecutor(max_workers=1, thread_name_prefix="multi-implant")` lazily spawns 0 threads at import and at most 1 thread across all panel lifetimes, eliminating overlapping native EDT jobs across rapid panel reopenings without blocking the Qt UI thread on `dispose()`.
- **Per-submission cancel token & `_disposed` guard (`MultiImplantStep`, lines 236–266):** Each `start()` allocates a fresh `Event()`, `invalidate()`/`dispose()` set `_cancel`, call `future.cancel()` to drop queued unstarted jobs, and clear `future = result = None`. Calling `start()` on a disposed step raises `RuntimeError`.
- **Mid-evaluation cancel check (`AssessmentRequest.evaluate`, lines 212–213):** Aborts with `CancelledError` between `check_common_insertion_path` and `planner._site_clearances` before native EDT work begins.

**Hostile probes executed (all PASS):**
- Verified 0 `multi-implant` worker threads at module import time.
- **61 rapid open/start/dispose cycles** while uncooperative slow worker #0 ignored `cancel` and raised `RuntimeError` on release (including repeated `start()` on the same step and double `dispose()`):
  - `peak_active = 1` (strictly serialized)
  - `worker_threads = 1` (zero thread leak)
  - `queued_cancelled = 72` (all queued cancelled jobs skipped without executing)
  - `stale_deliveries = 0` (no disposed panel returned stale results or leaked stale exceptions)
  - `max_dispose_ms = 0.0128 ms` (non-blocking)
  - Shared worker survived uncooperative worker exception and active-panel exception cleanly, delivering `"result:latest_ok"` and `"result:recovered"`.
  - Verified `AssessmentRequest.evaluate` aborts before `planner._site_clearances` when cancelled during `check_common_insertion_path`.
- **Clean subprocess shutdown:** Fresh Python process ran 62 `MultiImplantStep` lifetimes (with blocking slow worker + 60 rapid disposals + final job) and exited cleanly with code `0` in `1.886s` (no deadlock/hang at `atexit`).

## 4. Verbatim Verification Outputs

### 4.1. Targeted Pytest Suite (`.venv`, Python 3.14.6)
Command:
```bash
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 \
  tests/test_v2_47_safety_flipped_axis_and_dispose.py \
  tests/test_audit_v204.py \
  tests/test_v2_04_sleeve_collision_jaw_axis.py \
  tests/test_guide_pipeline.py \
  tests/test_safety_link.py \
  slicer/ImplantVN/tests/test_v2_24_multi_implant_ui.py
```
Output (exit `0`):
```text
........................................................................ [ 48%]
........................................................................ [ 97%]
...                                                                      [100%]
147 passed in 67.04s (0:01:07)
```

### 4.2. Independent Hostile Counterexample Probe Suite
Output (exit `0`, 31s):
```text
[PROBE 1] test_audit_v204.py diff integrity PASS (exact 1 xfail line removed, 0 assertions altered)
[PROBE 2] PCA flipped/perpendicular/tilted-plane matrix PASS (576 adversarial multi-implant cases)
vtk không có: SDF rơi về numpy (provenance 'numpy')
vtk không có: trích iso-surface rơi về marching_tets (provenance 'marching_tets')
[PROBE 3] Pipeline non-PCA (36 cases), z-boundary (18 cases), custom/search insertion dot (24 cases), & intact G1-G3/clearance PASS
[PROBE 4] Real demo bundles (real_lower & real_upper) PCA 1/1, 1/2, 1/4, 1/6 reversed-axis PASS
cần BENCH_RUN=backend,faces hoặc --run backend faces
[PROBE 5] MultiImplantStep 61-panel stress PASS: peak_active=1, worker_threads=1, queued_cancelled=72, stale_deliveries=0, max_dispose_ms=0.0128, mid_evaluate_cancel=OK, exception_recovery=OK
[PROBE 6] Clean subprocess shutdown after 62 MultiImplantStep lifetimes PASS (1.886s)
[AUDIT-V247] ALL HOSTILE PROBES PASS
```

### 4.3. `PythonSlicer` 3.9.10 Real-Case Check (`scripts/slicer_multi_implant_check.py`)
Command:
```bash
LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONPATH="$PWD" IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles \
  /Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer scripts/slicer_multi_implant_check.py
```
Output (exit `0`, 2m26s):
```text
3.9.10 (main, Mar  2 2025, 20:45:04) 
[Clang 14.0.6 (https://github.com/tru/llvm-release-build 686807a176470032c208f2 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V247/ivn/__init__.py
[V2-24] real_lower PASS blocked=True sinus_unknown=False edge=9.45808 angle=6.00 sleeve=8.42691 faces=12520 closed=1 Euler=2
[V2-24] real_upper PASS blocked=True sinus_unknown=True edge=9.45808 angle=6.00 sleeve=8.42691 faces=9532 closed=1 Euler=2
```

### 4.4. `Slicer 5.8.1` Qt/MRML Headless Check (`scripts/slicer_multi_implant_check.py`)
Command:
```bash
LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  PYTHONPATH="$PWD" IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles \
  /Users/dinhphuhuy/Applications/Slicer.app/Contents/MacOS/Slicer --no-splash --no-main-window \
  --additional-module-paths "$PWD/slicer/ImplantVN" --python-script "$PWD/scripts/slicer_multi_implant_check.py"
```
Output (exit `0`, 3m56s):
```text
qSlicerMarkupsModulePrivate::addToolBar: no main window is available, toolbar is not added
qSlicerSequencesModulePrivate::addToolBar: no main window is available, toolbar is not added
3.9.10 (main, Mar  2 2025, 20:45:04) 
[Clang 14.0.6 (https://github.com/tru/llvm-release-build 686807a176470032c208f2 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V247/ivn/__init__.py
[V2-24] Slicer 5.8.1, output: /var/folders/gl/cvf63k350k1cl4fg7gv20_vw0000gn/T/implantvn-v2-24-v9_dud8t
[V2-24] real_lower source=multi_frame
[V2-24] real_lower PASS blocked=True sinus_unknown=False edge=9.45808 angle=6.00 sleeve=8.42691 faces=12520 closed=1 Euler=2
[V2-24] real_lower Qt/MRML PASS drag, cancel, kit, case, ReviewGraph unchanged
[V2-24] real_upper source=multi_frame
[V2-24] real_upper PASS blocked=True sinus_unknown=True edge=9.45808 angle=6.00 sleeve=8.42691 faces=9532 closed=1 Euler=2
[V2-24] real_upper Qt/MRML PASS drag, cancel, kit, step, ReviewGraph unchanged
```

### 4.5. Portability, Windows Readiness & WP Gate
```text
$ PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py
OK: 0 portability violations found.

$ PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"
Windows readiness: 255 files, 0 findings (advisory)

$ PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --repo "$PWD" --wp V2-47 --base 112f7aa
OK: WP V2-47 passed anti-shortcut & anti-overfit gate.
```
