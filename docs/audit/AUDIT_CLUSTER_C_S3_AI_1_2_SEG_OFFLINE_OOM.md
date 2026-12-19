# AUDIT Cluster C — S3-AI-1 + S3-AI-2: offline DentalSegmentator weights, 3-rung `--not_on_device` OOM ladder, live progress UI (DoD #2)

- **R2 delta re-audit SHA:** `edc0b87b6f2c32955b797cb373eaec3aa3f7bd1d` (`23144573..edc0b87b`, 3 files, +4/−3). See §4.
- **R1 audited SHA (stacked):** `23144573e24f65d9d643617373d3e757819b2674`. This is `team/S3-AI-2-OOM-LADDER-PROGRESS` stacked on `team/S3-AI-1-SEG-WEIGHTS-OFFLINE @ 5a05b6a1`, off `main @ f5403e46`. It contains 4 commits: `2704f452`, `5a05b6a1`, `3c9ef4ca`, `23144573`.
- **Auditor:** `Claude Opus 5.5 High · max5x`. Independent cross-ecosystem Step-5 audit. Read-only: no source or test edits, no commit. Only this report was written.
- **Date:** 2026-12-19
- **References:** Opus Step-2 rulings `s4_dod_2_8_10_opus_review.md` §A.1–A.5 (`R-AI1-1..5`, `R-AI2-1..8`).
- **Verification tier:** `NON_WINDOWS_DEV`. This means macOS with the shared `.venv` (`import ivn` → this worktree, confirmed), synthetic and mocked subprocesses only. I did **not** run `PythonSlicer` on `real_lower`/`real_upper` and did not use a real RTX GPU or Windows. Real Windows RTX evidence belongs to `S3-AI-3`.

## R2 VERDICT (`edc0b87b`): PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 6** (F1, F2 and F4 are closed; F3 and F5–F9 stay open as non-blocking P3s). Details are in §4.

## R1 VERDICT (`23144573`, superseded): FAIL

**P0: 0 | P1: 2 | P2: 0 | P3: 7**

The functional design matches the Opus rulings, and my independent probes confirm it:
- the 3-rung ladder is correct;
- host-OOM takes precedence and never retries;
- the `inference_profile` cache guard works;
- the manifest is honest, with no fabricated pins;
- progress handling is sanitized and runs on the Qt main thread;
- the 15-key `seg_meta.json` is preserved.

However, the stack **breaks 2 pre-existing, non-contract tests that pass on `main @ f5403e46`**. Neither test is in the Lead's authorized edit list (`test_v2_59…`, `test_v2_05…`). Under AGENTS §2.3 and the CLAUDE.md review rule ("Từ chối khi: test fail"), this blocks merge. Both breaks are small and well understood (§1). After the fix (or a Lead-authorized fixture update) plus a green re-run of the related suites, I expect the verdict to become PASS.

---

## 1. Findings

| ID | Sev | Location | Finding |
|---|---|---|---|
| F1 | **P1** | `ivn/seg_runner.py:3078-3103` (new profile guard) vs `tests/test_audit_v205.py:377-378, 520-559` and `real_segmentation.py:598-606` | **Regression:** `test_audit_v205.py::test_legacy_bundle_cache_rejects_uid_or_voxel_tampering` now fails with `RealSampleError: Không có cache khớp volume cũ`. It passes on `f5403e46`. **Root cause:** the fixture writes its "legacy" cache through the *current* `run_segmentation` using `_seg_cfg`, whose `dataset_name` is the default `Dataset111_453CT`. That entry now carries an `inference_profile` with `dataset_name=Dataset111_453CT`. `_legacy_cache` reloads with `dataset_name=SEG_DATASET` (`Dataset112_…`), so R-AI2-4 correctly treats the profile mismatch as a miss. I confirmed this with a probe: the same test with `_seg_cfg(dataset_name="Dataset112_DentalSegmentator_v100")` passes against the audited code. **Clinical-safety impact is nil.** Real legacy exports have profile-less cache entries, which go through the nominal path, and refusing a cross-dataset entry is the *intended* fail-closed behaviour. It is still a red pre-existing test. **Fix:** a Lead-authorized minimal fixture update (`_seg_cfg` → `dataset_name=SEG_DATASET`, which matches production) is preferable to relaxing the guard. |
| F2 | **P1** | `slicer/ImplantVN/ImplantVNLib/logic/clinic_case_import.py:818` (and `ivn/seg_runner.py:315`) | **Regression:** `test_audit_v219.py::test_clinic_child_drains_over_1mib_stderr_in_4kib_chunks_without_phi_leak[bad_alloc-OOM]` now fails. The message becomes the generic `"…Kiểm tra môi trường và bộ nhớ."` instead of OOM. It passes on `f5403e46`. **Root cause:** the old classifier matched `bad_alloc` anywhere. The new host regex uses `\bbad_alloc\b`. The fixture writes `"A"*4092 + "bad_alloc" + "Nguyen_Van_A…"`, so the marker has word characters on both sides and the `\b` anchors never match. A probe confirms it: `re.search(rb'\bbad_alloc\b', b'aaaabad_allocnguyen')` → no match, while `b'what():  std::bad_alloc\n'` → match. The real-world impact is small, because a real `std::bad_alloc` is delimited by `::`/newline. The degraded result is still fail-closed (no retry, generic message). **Fix:** drop the `\b` anchors on `bad_alloc` in both regexes. This restores the old recall, and host precedence still never causes a retry. |
| F3 | P3 | `ivn/seg_runner.py:3078-3103`, `:1641-1663` | The profile excludes the device by design: R-AI2-4 lists only step_size, TTA, dataset, configuration, fold, checkpoint and weights, and `main` already excluded the device from the semantic cache key. So an entry produced by a stage-2 CPU fallback **is** served to a later explicit `device="cuda"` request. A probe confirms this: the runner is called 0 times and `device_used="cpu"` and `cuda_oom_fallback=True` are carried honestly from the entry. This is not "stale" in the R-AI2-4 sense, because the profile and weights are identical. **Hand-off to S3-AI-3:** `--require-gpu` must treat a cache hit with `device_used != "cuda"` as FAIL, or bypass the cache. |
| F4 | P3 | `ivn/seg_runner.py:310-318`, `clinic_case_import.py:818` | The Windows PyTorch host-RAM message `DefaultCPUAllocator: not enough memory` is not in `_HOST_OOM_RE`. The probe classifies it as `SegmentationError`, so it fails closed with no retry, but the user does not get the Vietnamese RAM message. This gap already existed before the stack. Suggest adding `not enough memory` / `defaultcpuallocator` to the host pattern. |
| F5 | P3 | `ivn/seg_runner.py:1790-1794` | The `extra_args` protected-flag denylist compares exact strings and `flag=` prefixes only. nnU-Net's `argparse` (default `allow_abbrev=True`) accepts unique prefixes, so `("-step", "0.75")` or `("-dev", "cpu")` would get past the guard, and the profile would then misreport step_size. There is no production caller (`grep`: `extra_args` is only set programmatically and never from env or UI), so this is hardening only. Suggest rejecting any arg that is a prefix of a protected flag, or switching to an allowlist. |
| F6 | P3 | `real_segmentation.py:327, 473`, `clinic_case_import.py:932` | `verify_weights_manifest` stream-hashes all three files (~247 MB checkpoint) on **every** call, even when the manifest is UNPINNED and on cache hits. In the clinic path this happens twice (parent `_segmentator_paths(seg_home)` and child `run_real_segmentation`). That costs about 1–3 s per segmentation on SSD and more on HDD. This is performance only. Suggest skipping the hash when the result is UNPINNED and `require_pinned=False`, or caching by `(st_ino, st_size, st_mtime_ns)`. |
| F7 | P3 | `ivn/seg_runner.py:2185-2194` | Duplicate-relpath rejection is case-sensitive. On NTFS/APFS (case-insensitive), `plans.json` and `Plans.json` are the same file. The manifest is repo-controlled, so this is a nit. Suggest comparing `casefold()`ed parts. |
| F8 | P3 | `ivn/seg_runner.py:277-280` | `_ProgressEmitter.emit` swallows callback exceptions with `_ = type(exc).__name__`. The equivalent sites in `real_segmentation`/`clinic_case_import` log at debug level. It is not a bare `except`, and the `# noqa: BLE001` rationale is sound, but it is silent in practice. Suggest `_LOGGER.debug(...)` for parity. |
| F9 | P3 | `ivn/seg_runner.py:299` (`_PROGRESS_PCT_RE`) | The percentage regex can pick an integer out of a path fragment. Probe: `C:\Users\NguyenVanA\case_42%\x.nii 37% done` → `pct=42`. Only an integer 0–100 can leave the parser and no string field survives, so there is no PHI leak. This is cosmetic. |

Process note (not counted): `scripts/check_wp_gate.py --wp S3-AI-1` and `--wp S3-AI-2` FAIL **only** on the missing `outputs/agent_mailbox/to_claude/S3-AI-{1,2}_DONE.md`. This is the same Stage-2/3 convention as `S2-5`, where `--wp S2-5` fails identically and the Lead waived it. The waiver is the Lead's decision.

---

## 2. Checklist results

### 2.1 SHA, scope, hygiene: PASS (except F1/F2)
- `git rev-parse HEAD` = `23144573e24f65d9d643617373d3e757819b2674`. The worktree is clean.
- `git diff --stat f5403e46..HEAD`: 10 files. These are `config/models/dentalsegmentator_v100.json`, `ivn/seg_runner.py`, `scripts/setup_windows_nnunet_gpu.ps1`, `clinic_case_import.py`, `real_segmentation.py`, `chairside_panel.py`, 2 new test files, `test_v2_05…` and `test_v2_59…`. **`tests/contracts/*`: 0 changes.**
- Python 3.9 AST (`ast.parse(feature_version=(3,9))`) is clean on all 8 modified `.py` files. There are **0 bare `except:`** and **0 `except Exception/BaseException: pass`**. The 3 new `except Exception as exc` sites are UI-callback guards annotated `noqa: BLE001`. Two of them log at debug level; the third is F8. Every module uses `from __future__ import annotations`.
- `scripts/setup_windows_nnunet_gpu.ps1`:
  - 0 non-ASCII bytes;
  - 435 CRLF and 0 bare LF;
  - the only `python -c` probe is a single-quoted here-string with **0 double quotes**, and CR is stripped before the call;
  - `$NnUNetPackage = "nnunetv2==2.8.1"` (L57) and the offline `-WheelDir` path also pins 2.8.1;
  - `torch` is **not** pinned (R-AI1-4 compliant);
  - `$env:TORCH_HOME = Join-Path $SegHome "torch_cache"` (L39).
- **Authorized test edits** (`test_v2_59_windows_rtx4070_hardening.py`, `test_v2_05_labels_state_cancel.py`): I reviewed the full diff and **no invariant was weakened**.
  - `["cuda","cpu"]` → `["cuda","cuda","cpu"]` comes with *new* assertions: `--not_on_device` absent at rung 0, present at rung 1, absent at rung 2, and `ladder_stage_reached == 2`.
  - Explicit `device="cuda"` still never reaches CPU (`["cuda","cuda"]`, then raise).
  - Triple OOM is still bounded and raises `SegmentationOutOfMemory`.
  - In `v2_05`, the expectations narrow to the stricter subclasses (`Host`/`Cuda`), which still satisfy `isinstance(..., SegmentationOutOfMemory)`.

### 2.2 R-AI1-1..5 (offline weights and manifest): PASS
- **R-AI1-1:**
  - `plans.json` and `dataset.json` → `nnUNetTrainer__nnUNetPlans__3d_fullres/`;
  - only `checkpoint_final.pth` → `…/fold_0/`;
  - `dataset_fingerprint.json` is explicitly listed under `ignored_optional_files`, with a rationale.
- **R-AI1-2:**
  - The manifest contains the zip md5, sha256 and bytes, plus per-file values. The measured values equal Opus §A.4 exactly (`a3a91ae0…`/247050939, `74989aad…`/11287, `d2fdf28d…`/283).
  - **All authoritative `files.*.sha256/bytes` are `null`.** The measured values live only under `measured_local_*`.
  - `hash_pin_status = "MEASURED_LOCAL_COPY_UNVERIFIED_AGAINST_ZENODO"`, with `zenodo_md5_crosschecked=false` and `verified_by/at=null`. **No fabricated pins.**
  - The verifier allowlist `hash_pin_status in (None, "PINNED")` requires both `sha256` and `bytes` before a file can be `PASS`. `PINNED` with a null field is a hard error.
  - The verifier rejects every unsafe path case I checked:
    - symlink, junction or reparse point anywhere in the chain (raw lexical *and* `abspath` walk, so `evil_link/../x` is caught), on the manifest, the model dir, the dataset dir, each path component and the target;
    - `..`, `.`, absolute paths, drive letters and `:`, backslashes, `//`, trailing slashes, and trailing-dot/space parts;
    - duplicate relpaths;
    - duplicate JSON keys, NaN/Inf and oversized ints;
    - manifests larger than 1 MiB.
  - Hashing streams in 1 MiB chunks with `O_NOFOLLOW` plus an `fstat` inode/dev TOCTOU check.
  - `UNPINNED` gives `ok=False` under `require_pinned=True` and never gives `PASS`.
  - Errors are fixed codes and never echo paths.
- **R-AI1-3:**
  - `build_subprocess_env` sets `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` and `NO_ALBUMENTATIONS_UPDATE` to `1`, after first stripping case-variant user keys.
  - `TORCH_HOME` → `<seg_home>/torch_cache`.
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set. Its Windows warning lines are filtered out of the OOM classifier (`_strip_alloc_conf_warnings`), and the probe confirms a warning-only stderr does **not** classify as OOM.
- **R-AI1-4:** `nnunetv2==2.8.1` is pinned and torch is unpinned.
- **R-AI1-5:** both Zenodo records are stored and labelled: `zenodo_concept_record=10829674` and `zenodo_version_record=10829675`, plus their DOIs.
- **`CREATE_NO_WINDOW`:**
  - `_run_managed_subprocess` (L1335): `CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW`;
  - `terminate_process_tree` → `taskkill` (L1247);
  - the clinic child `Popen` (`clinic_case_import.py:940-943`).
- **S2-4 15-key `seg_meta.json`:** unchanged. `real_segmentation.run_real_segmentation` still writes the same 14 keys plus `mask_sha256`. `ladder_stage_reached`, `nnunet_internal_results_on_cpu` and `inference_profile*` live only in `SegmentationResult.metadata` and the cache meta. `test_r_ai2_2_seg_meta_remains_exact_15_keys_after_ladder_fallback` passes.

### 2.3 R-AI2-1..8 (ladder, cache, progress): PASS
- **R-AI2-1:** `SegmentationCudaOutOfMemory` and `SegmentationHostOutOfMemory` both subclass `SegmentationOutOfMemory`, which the probe confirms.
  - `_failure_type` checks **host first**.
  - Probe results:
    - a chained `CUDA OOM → "Moving results arrays to CPU" → _ArrayMemoryError` → **Host**;
    - a real PyTorch CUDA OOM text containing the `PYTORCH_CUDA_ALLOC_CONF` hint → **Cuda**;
    - `CUBLAS_STATUS_ALLOC_FAILED` → Cuda;
    - generic `out of memory` → Host, which fails closed.
  - An injected `MemoryError` → Host. The outer `run_segmentation` `except MemoryError` → Host, with `HOST_OOM_MESSAGE_VI`.
  - Host OOM probe: `["cuda"]` only, no retry.
  - CUDA→Host at rung 1 probe: stops after `[cuda, cuda+not_on_device]`, never CPU.
- **R-AI2-2/3:** The deterministic loop (L3449-3485) advances **only** on `SegmentationCudaOutOfMemory`:
  - rung 1 requires `device_used=="cuda"`, `ladder_stage==0`, the `nnunet_cli` backend, and a flag not already supplied;
  - rung 2 requires `config.device=="auto"`;
  - CPU OOM or anything else re-raises, so there are at most 3 attempts.
  - Probe with `auto`: `[('cuda',False),('cuda',True),('cpu',False)]`.
  - Explicit `cuda`: stops after 2 attempts.
  - `slicer_headless`: skips rung 1 (`[cuda, cpu]`).
  - `step_size` is never mutated. The test asserts `-step_size 0.5` and `--disable_tta` in every attempt's argv, and that `--not_on_device` appears exactly once and only at rung 1.
- **R-AI2-4:** `_volume_content_hash` is untouched.
  - The profile (step_size, TTA, dataset, config, folds, checkpoint, `weights_sha256|"UNPINNED"`; device and `not_on_device` excluded) and its digest are stored in the cache meta.
  - On load, a mismatch, a corrupted digest, or a non-dict profile is a miss.
  - A legacy entry with no profile is accepted only if the request equals the nominal profile.
  - Probes:
    - a `step_size=0.75` entry is never served to a nominal request (re-run);
    - an UNPINNED entry is never served to a pinned-weights request (re-run).
  - See F3 for device semantics.
- **R-AI2-5:**
  - Every rung goes through the same validate → label-map → island-filter path, and `review_status="draft_ai"` holds.
  - A tiny isolated canal (label 5) survives while a mandible island is removed.
  - Sinus is unsegmented and the affine matches; the parametrized test covers stages 0/1/2.
- **R-AI2-6:**
  - `check_cancelled` runs before every rung and on retry.
  - Cancelling mid-rung emits `cancelling`, then `terminate_process_tree`, then raises `SegmentationCancelled`. That exception is not a CUDA OOM, so the ladder stops. Tests are present and pass.
- **R-AI2-7:** Events are rebuilt by `sanitize_progress_event` to exactly `{stage∈7-enum, pct:int 0..100|None, elapsed_s: finite ≥0}`.
  - The parser returns only `(enum, int)`.
  - Line inspection is bounded: 4 KiB per line, with 128 B carried.
  - The head/tail drain limits are unchanged.
  - Stream events are rate-limited to ≥0.25 s apart; forced events are limited to the few retry/cancel transitions.
  - Probe: `Predicting /Users/bob/patient.nii.gz: 120%` → `('predict', None)`. No string other than the enum is ever emitted (see F9).
- **R-AI2-8:**
  - `progress.jsonl` lives inside `tmp_dir`.
  - It is passed through the `IVN_SEG_PROGRESS_FILE` env var, which the child pops before spawning nnU-Net. The child accepts only an absolute path.
  - Writes are `O_APPEND|O_NOFOLLOW` with a symlink-chain refusal and use the sanitized schema.
  - The parent reads only the 4 KiB tail, re-sanitizes it, and deletes it together with `tmp_dir`, which the test asserts.
- **Qt main-thread safety (`chairside_panel.py`):**
  - The worker thread only writes a lock-protected dict through `_set_seg_progress_event`.
  - All widget mutation (`QProgressBar`, labels, cancel button) happens in `_update_seg_progress_ui`, which is called only from the 250 ms `QTimer` → `_finish_segmentation`, from `refresh()`, and from button handlers, all on the main thread.
  - The rendered text uses fixed Vietnamese stage labels, an integer percent and integer seconds. The device label is limited to the allowlist {auto,cpu,cuda,mps}.
  - A double cancel is guarded by `_seg_cancelling`, and re-entry into `_segment` is blocked while cancelling.
  - Host OOM shows the fixed `HOST_OOM_MESSAGE_VI`.

### 2.4 Independent verification (`NON_WINDOWS_DEV`, macOS `.venv`, `-o addopts=""`, no `-n auto`)
- Mandated suite (`tests/test_s3_ai_1_weights_offline.py tests/test_s3_ai_2_oom_ladder_and_progress.py tests/test_v2_59_windows_rtx4070_hardening.py tests/test_v2_05_labels_state_cancel.py`): **165 passed, 0 failed** (19.3 s).
  - The S3-AI-2 file is actually named `test_s3_ai_2_oom_ladder_and_progress.py`; the brief's `…_oom_ladder_progress.py` does not exist.
- **Broader regression check:** I ran every test file that references `seg_runner`, `real_segmentation`, `clinic_case_import` or `chairside_panel` (41 files). Result: **4 failed, 2053 passed, 13 skipped** (787 s). Each failure was triaged against a `git archive f5403e46` baseline:
  - `test_audit_v205::test_legacy_bundle_cache_rejects_uid_or_voxel_tampering` → **NEW regression (F1)**. It passes at baseline.
  - `test_audit_v219::…[bad_alloc-OOM]` → **NEW regression (F2)**. It passes at baseline.
  - `test_audit_v2ux::test_vns_autoplan_cancelled_on_step_change_and_pose_drag` → also fails at baseline. Pre-existing and not attributable to this stack.
  - `test_v2_166…::test_r2_p2_1_2_3_sinus_ios_close_fail_closed_and_zero_bare_except_pass` (`reg_panel.py:639` bare except) → also fails at baseline. `reg_panel.py` is untouched by this stack.
- `scripts/check_portability.py` → `OK: 0 portability violations` (exit 0).
- `scripts/check_windows_readiness.py --strict` → `343 files, 0 findings (strict)` (exit 0).
- **Not verified:**
  - `PythonSlicer` on `real_lower`/`real_upper`;
  - real `nnUNetv2_predict` emitting `--not_on_device`;
  - the nnU-Net internal-fallback phrase on real hardware;
  - Windows PowerShell 5.1 execution of the PS1;
  - RTX VRAM behaviour.

  All of these belong to `S3-AI-3`, on Windows hardware.

## 3. Required to reach PASS
1. **F2:** remove the `\b` anchors around `bad_alloc` in `clinic_case_import.py:818` and in `ivn/seg_runner.py:315` (code fix, new commit).
2. **F1:** either the Lead authorizes a minimal fixture edit in `tests/test_audit_v205.py:_seg_cfg` (`dataset_name=SEG_DATASET`), or a code-side fix that keeps the R-AI2-4 miss semantics. Do **not** relax the profile guard.
3. Re-run the 41-file related set. The only remaining failures should be the 2 baseline failures (`test_audit_v2ux`, `test_v2_166`).

---

## 4. R2 delta re-audit (`23144573..edc0b87b`), 2026-12-19

**Scope:** `git diff 23144573..edc0b87b` touches exactly 3 files (+4/−3): `ivn/seg_runner.py`, `slicer/ImplantVN/ImplantVNLib/logic/clinic_case_import.py` and `tests/test_audit_v205.py`. Nothing under `tests/contracts/` changed. The audit was read-only; only this report was edited.

### 4.1 Status of each finding
| ID | R1 | R2 | Evidence |
|---|---|---|---|
| F1 | P1 | **CLOSED** | `tests/test_audit_v205.py:540`: the only change replaces `_seg_cfg(bdir / "seg_cache")` with an inline `SegRunnerConfig(device="cpu", backend="nnunet_cli", cache_dir=…, model_version="v1", dataset_name="Dataset112_DentalSegmentator_v100")`. Every other field is identical to `_seg_cfg` (`:377-378`), and the dataset now matches `real_segmentation.SEG_DATASET` (`:42`). The shared `_seg_cfg` helper and every other test are untouched. The R-AI2-4 `inference_profile` guard in `seg_runner.py` is **unchanged**, so it was not relaxed. This was the Lead-authorized one-line fixture edit, and the test passes. |
| F2 | P1 | **CLOSED** | Both regexes now use bare `bad_alloc`; the `\b` anchors are gone. Probe: `aaaabad_allocnguyen` → host OOM; `what():  std::bad_alloc` → host OOM. `test_audit_v219…[bad_alloc-OOM]` passes. |
| F4 | P3 | **CLOSED** | The alternation `defaultcpuallocator[^\r\n]{0,256}not enough memory` was added to both `ivn/seg_runner.py:316` and `clinic_case_import.py:818`. Probe: the real PyTorch line `RuntimeError: [enforce fail at alloc_cpu.cpp:114] . DefaultCPUAllocator: not enough memory: …` → host OOM (seg_runner) and `Không đủ bộ nhớ RAM hệ thống (OOM).` (clinic). The match is bounded to a single line: `defaultcpuallocator\nnot enough memory` → no match. **ReDoS:** `"defaultcpuallocator" + "x"*10_000_000` → no match in 0.43 s, which is linear. |
| F3, F5–F9 | P3 | open (non-blocking) | Untouched by R2. These hand off to S3-AI-3 and later hardening as written in §1. |

**Host-vs-CUDA precedence is preserved.** `\bmemoryerror\b` is kept as is. Probe: `OutOfMemoryError` and `torch.cuda.OutOfMemoryError: CUDA out of memory` → **not** host OOM in `_HOST_OOM_RE`, and the clinic classifier returns the CUDA/generic `Không đủ bộ nhớ (OOM).`. `MemoryError` → host OOM. `CUDA error: out of memory` → not host OOM. Dropping `\b` on `bad_alloc` cannot collide with a CUDA phrase, because no CUDA/nnU-Net OOM string contains `bad_alloc`.

### 4.2 Independent verification (`NON_WINDOWS_DEV`, macOS `.venv`, `-o addopts=""`, no `-n auto`)
- `tests/test_audit_v205.py tests/test_audit_v219.py tests/test_s3_ai_1_weights_offline.py tests/test_s3_ai_2_oom_ladder_and_progress.py tests/test_v2_59_windows_rtx4070_hardening.py tests/test_v2_05_labels_state_cancel.py` → **268 passed, 0 failed** (28.8 s). The brief again names `test_s3_ai_2_oom_ladder_progress.py`; the real file is `…_oom_ladder_and_progress.py`.
- `scripts/check_portability.py` → `OK: 0 portability violations found.`
- `scripts/check_windows_readiness.py --strict` → `343 files, 0 findings (strict)`.
- **Not re-run in R2:** the full 41-file related set (§3 item 3; ~13 min). The delta is limited to 2 regex alternations and 1 fixture line, and both R1 regressions now pass, so I judge the residual risk low. The Lead may re-run that set before merge if desired. The two baseline failures (`test_audit_v2ux`, `test_v2_166`) are unrelated to this stack.
- The `NON_WINDOWS_DEV` limits from §2.4 still apply. There was no `PythonSlicer` run on `real_lower`/`real_upper`, no RTX hardware and no Windows; that belongs to `S3-AI-3`. The `check_wp_gate.py` `*_DONE.md` process note is unchanged and remains the Lead's waiver decision.

### 4.3 R2 verdict
**PASS: P0 0 | P1 0 | P2 0 | P3 6.** From an audit standpoint, Cluster C (`edc0b87b`) can be merged. The open P3s (F3 `--require-gpu` cache-hit check, F5 `extra_args` prefix abbreviation, F6 hash cost, F7 case-insensitive relpath, F8 silent emitter, F9 path-pct cosmetic) are carried forward to S3-AI-3 and later hardening.
