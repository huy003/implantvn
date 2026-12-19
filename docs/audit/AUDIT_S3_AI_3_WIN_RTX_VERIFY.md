# AUDIT — S3-AI-3: 1-Command Windows RTX AI CBCT Segmentation Verifier (DoD #2)

- **Audited SHA:** `9bb6e0c7` (`9bb6e0c7d1d970fc29a9edf8e6edd23e90551bba`, branch `team/S3-AI-3-WIN-RTX-VERIFY`)
- **Base:** `f5403e46` (`main`)
- **Auditor:** Claude Opus 5.5 High · max5x (Independent Cross-Ecosystem Step 5)
- **Implementer / pre-hardener:** Gemini 4 Neon High / Gemini Helium (XHigh)
- **Date:** 2026-12-19
- **Worktree:** detached audit worktree `AUDIT-S3-AI-3` (no code/test changes, no commit)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 2 | P3: 4**

Verification level: **synthetic / mocked only** (macOS dev host, `.venv`, injected probe runner, injected runner_fn, injected VRAM sampler). This audit does **not** show that DoD #2 passes on a real Windows RTX host. That still needs a real run of the runbook command on a Windows + RTX workstation, and it is blocked until a pinned weights manifest exists (see P3-3).

---

## 1. Exact SHA & scope hygiene — PASS

| Check | Result |
|---|---|
| `git rev-parse HEAD` | `9bb6e0c7d1d970fc29a9edf8e6edd23e90551bba` ✔ |
| `git diff --stat f5403e46..HEAD` | exactly 3 new files: `scripts/verify_win_rtx_ai_seg.py` (+2643), `tests/test_verify_win_rtx_ai_seg.py` (+959), `docs/RUNBOOK_WINDOWS_RTX_AI_SEG.md` (+107) ✔ |
| `qt` / `slicer` imports at module load | none. Top-level imports are stdlib, `numpy`, `ivn.*`. `ImplantVNLib.logic.*` is imported lazily inside functions and is pure logic ✔ |
| Python 3.9 AST (`ast.parse(..., feature_version=(3,9))`) | script + test both clean ✔ |
| Bare `except:` / `except …: pass` | zero. All `except Exception` sites either assign a fail-closed value, return an error code, or re-raise. The ones at L223–279 are inside the `_EXTERNAL_CUDA_PROBE_CODE` string that runs in the external venv ✔ |

## 2. Opus Step 2 rulings (§A.3–A.5)

### R-AI1-1 weights layout — PASS
`check_weights_integrity` (L821+) puts `plans.json` and `dataset.json` in `…/Dataset112_DentalSegmentator_v100/nnUNetTrainer__nnUNetPlans__3d_fullres/` and only `checkpoint_final.pth` in `fold_0/`. `dataset_fingerprint.json` is not required.
- Independent probe: moving `plans.json` and `dataset.json` into `fold_0/` (the old wrong layout) → `MISSING` ✔
- Hashes are never guessed. Without a manifest the status is `UNPINNED`. Manifest conflicts, non-int/negative/inconsistent `byte_size`, unparsable manifests and non-object manifests all map to `MISMATCH` ✔

### §A.5 PASS gating — PASS
- `overall_ok = all(checks) and host.windows_host is True and weights_sha256_status == "PASS"` (L2338). Independent probes:
  - `sys_platform="linux"` with everything else ideal → `FAIL`, flag `NON_WINDOWS_DEV` ✔
  - manifest absent → `UNPINNED` → `FAIL` ✔
- `--require-gpu`: `stage_2_or_cpu` covers `device_used != "cuda"`, `cuda_oom_fallback`, `ladder_stage_reached == 2`, and any `fallback_stage` outside `{none, not_on_device, retry_not_on_device}`. It sets `REQUIRE_GPU_CPU_FALLBACK_OR_NON_CUDA` and flag `REQUIRE_GPU_FAILED`. Tests cover both the CUDA-unavailable auto→CPU path and the OOM→CPU path ✔
- Without `--require-gpu`, `gpu_execution_ok` still requires `device_used == "cuda"`, so a CPU run can never PASS (stricter than the ruling) ✔
- `ladder_stage_reached` and `nnunet_internal_results_on_cpu` appear in `telemetry`. Detection only matches fixed constant phrases, and raw stdout/stderr is never copied into the report: the probe's `_stderr_text` is dropped, and stdout is parsed as JSON and passed through allow-list sanitizers (`_SAFE_VERSION_TOKEN_RE`, `_SAFE_ARCH_TOKEN_RE`, GPU chip allow-list) ✔. See P2-2 for a limit on how useful that field is.

### Windows `.cmd`/`.bat`/trailing-dot (CVE-2024-24576) — PASS
`_resolve_native_predictor_path` accepts only `venv\Scripts\nnUNetv2_predict.exe` as a regular, link-free file whose name has no trailing dot or space. Any `nnunetv2_predict.cmd/.bat` (case-insensitive, after stripping trailing `" ."`) or a trailing-dot `.exe` variant → `REJECTED_WINDOWS_BATCH_PREDICTOR`. The predictor that was checked is the same path passed to `SegRunnerConfig.executable_path`, so the check and the use cannot drift apart. `shell=False` and `CREATE_NO_WINDOW` are set. Parametrized tests cover the variants ✔

### Symlink/junction rejection — PASS
`seg_runner._path_chain_has_symlink` / `_has_symlink_in_chain` check `IO_REPARSE_TAG_MOUNT_POINT`/`SYMLINK` plus `FILE_ATTRIBUTE_REPARSE_POINT`, applied to:
- `seg_home`
- venv python
- `Scripts` dir and predictor
- the weights config dir and each weight file
- the manifest
- the `verify_cache` dir
- the output report (checked before mkdir, after mkdir, and again right before `atomic_replace_with_retry`)

Independent probe: a symlinked `nnUNet_results` → `SYMLINK_REJECTED` ✔

### S2-4 15-key `seg_meta.json` round-trip — PASS (honest)
`verify_s2_4_contract_roundtrip` does the following:
1. Stages a real `RealSampleBundle` into a temp `IVN_CLINIC_CASE_DIR` (the env var is restored in `finally`).
2. Writes `seg.npz` and a 15-key `seg_meta.json`.
3. Goes through the production `clinic_case_import.attach_precomputed_segmentation`.
4. Re-reads the published files from disk and checks:
   - exact key-set equality on both the published and attached meta
   - per-value equality, with `runtime_seconds` compared by `isclose` and `cuda_oom_fallback` required to be a real `bool`
   - `mask_sha256` matches the actual bytes
   - `allow_pickle=False` load
   - bool dtype, exact shape, bit-exact masks, and a closed npz field set
   - `draft_ai`, sinus string contains `UNKNOWN` and no `maxillary_sinus` mask
   - production `load_segmentation` round-trip equality

`EXPECTED_S2_4_META_KEYS` has exactly 15 entries ✔. This is a real contract exercise, not a self-comparison.

### Zero host-path / username / PHI leak — PASS
`assert_zero_phi_and_path_leaks` reuses the `dibix_windows_package_check` scrubber and adds:
- an absolute-path regex
- a DICOM PHI key regex
- an email regex
- literal and JSON-escaped matching (both `/` and `\` variants) for the repo root, seg_home (raw and resolved), `Path.home()` and its basename, `USER`/`USERNAME`/`LOGNAME`/`COMPUTERNAME`/`HOSTNAME`, and `%TEMP%`/`%APPDATA%`-style env vars
- the `--out` and `--weights-manifest` paths

It runs on the report dict, on the atomic file write, on `--json` stdout, and on the human summary. Scrub and unexpected errors print only fixed codes or the exception type name. Independent probe: a home path in a value → `VerifyReportScrubError` ✔

## 3. Independent `.venv` verification

```
PYTHONPATH="$PWD:$PWD/slicer/ImplantVN:$PWD/scripts" \
  /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts="" -q tests/test_verify_win_rtx_ai_seg.py
→ 48 passed in 3.65s

.venv/bin/python scripts/check_portability.py
→ OK: 0 portability violations found. (rc=0)
```

Independent auditor probe (`/tmp/ivn_audit_s3ai3/probe.py`, outside the repo), with results:

| Probe | Result |
|---|---|
| non-Windows host | FAIL + `NON_WINDOWS_DEV` ✔ |
| UNPINNED manifest | FAIL ✔ |
| old `fold_0` layout for plans/dataset | `MISSING` ✔ |
| symlinked `nnUNet_results` | `SYMLINK_REJECTED` ✔ |
| home-path leak | scrub raises ✔ |
| cache-hit re-run without `--no-cache` | **PASS with 0 inference calls** → P2-1 |

---

## Findings

### P2-1 — `overall_status == "PASS"` can come from a cache hit with zero inference when `--no-cache` is omitted
`scripts/verify_win_rtx_ai_seg.py` L1496 (`no_cache_fresh_ok = (not res.from_cache) if no_cache else True`) and L2338 (`overall_ok`).
**Repro (auditor probe):** run the mocked Windows PASS scenario once without `--no-cache`, which fills `<seg_home>/verify_cache`. Then run again with a `runner_fn` that raises if called. Result: `overall_status: PASS`, `from_cache: true`, runner called 0 times, `wall_seconds_inference: 0.0021`.
**Impact:** the default 1-command invocation (`python scripts/verify_win_rtx_ai_seg.py`) can exit 0 and certify DoD #2 without running nnU-Net on the GPU. The cache lives inside `seg_home`, so a copied `seg_home` carries a PASS to a host whose GPU never ran inference. VRAM peak and timing are then meaningless.
**Why P2, not P1:** the report does disclose the situation (`options.no_cache: false`, `telemetry.from_cache: true`), and every DoD command in `RUNBOOK_WINDOWS_RTX_AI_SEG.md` passes `--require-gpu --no-cache`.
**Fix:** require `res.from_cache is False` for `overall_ok` (keep the cache round-trip as a separate check), or make `--no-cache` the default and fail on `from_cache`.

### P2-2 — `nnunet_internal_results_on_cpu` is effectively always `false` on real runs
L1301–1313. Detection reads `metadata["nnunet_internal_results_on_cpu"]` or matches phrases in `metadata["warnings"]`. But `ivn/seg_runner.py` (L2443–2466) only ever puts its own fixed strings into `warnings`: the sinus warning and the CUDA-OOM-retry string. nnU-Net's internal `perform_everything_on_device=False` retry text stays in subprocess output and never reaches metadata. So on a real run the field reports `false` when the honest answer is "not observed". The PASS gate does not use this field, which matches the §A.5 telemetry-only intent.
**Fix:** report `null` / `"UNKNOWN"` when the signal is unavailable, or have `seg_runner` set a boolean from fixed-constant stdout matching (still without echoing the text).

### P3-1 — `gpu_arch_supported` is computed but not gated
L731 computes it, but it is not in `checks`. A torch build without the GPU's `sm_XX` (e.g. an RTX 50xx with an older cu12x wheel) shows up only as a later inference failure, not a clear probe check. Consider adding it to `checks` or flagging `GPU_ARCH_UNSUPPORTED`.

### P3-2 — Ladder stage 1 is not reachable on the real path
`seg_runner` emits neither `ladder_stage`/`ladder_stage_reached` nor `fallback_stage`/`not_on_device`. So `_extract_ladder_stage_reached` can only produce 0 (cuda) or 2 (cpu/OOM) on real runs; stage 1 is only exercised through injected metadata in tests. This is honest and fail-safe. Documented for Lead awareness.

### P3-3 — No pinned manifest exists, so every real run currently reports FAIL
`config/models/dentalsegmentator_v100.json` does not exist at `9bb6e0c7`. Every real Windows run will report `UNPINNED` → `FAIL` unless `--weights-manifest` is supplied. This is correct under the ruling, but DoD #2 cannot close until a manifest pinned to Zenodo 10829675 is committed through a separate WP.

### P3-4 — VRAM budget check is lenient
`vram_within_budget` only checks `peak_vram_mib < total_vram_mib`. Because nvidia-smi samples the whole device, the peak includes other processes. That is acceptable as an informational check, but it is not a real VRAM-budget gate for the 8 GB / 12 GB RTX tiers. Consider recording the baseline-subtracted delta.

---

## Conclusion
The 3-file scope is clean. Every Opus Step 2 ruling is implemented and fails closed:
- R-AI1-1 weights layout
- never PASS on a non-Windows host or with UNPINNED weights
- `--require-gpu` hard fail on stage 2 / OOM
- ladder and internal-CPU telemetry without echoing raw output
- CVE-2024-24576 batch-predictor rejection
- symlink/junction rejection across all paths
- an honest S2-4 15-key round-trip
- a multi-layer zero-leak scrub

Tests (48/48) and the portability check pass. No P0/P1. **VERDICT: PASS.** P2-1 (cache-hit PASS) is recommended for a fix before this tool's output is used as DoD #2 evidence. Until then, DoD evidence must come from the runbook command with `--require-gpu --no-cache`, and the report must show `from_cache: false`.
