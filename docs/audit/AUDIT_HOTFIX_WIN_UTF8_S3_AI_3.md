# AUDIT — HOTFIX-WIN-UTF8-S3-AI-3 @ `a3b52f51`

- **Auditor:** Claude Opus 5.5 (independent cross-ecosystem Step 5, max5x)
- **Date:** 2026-12-19
- **Base:** `main @ b65d31dd` → **Audited:** `a3b52f51f3059f41ecf4fc469d280ccf826d5274`
- **Scope:** fix 3 `[SUBPROCESS_UTF8]` strict findings in `scripts/verify_win_rtx_ai_seg.py` (`_default_probe_runner`, `_query_nvidia_smi_vram_mib`, `_query_gpu_compute_pids`)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 2**

## 1. Diff scope
`git diff --stat b65d31dd..a3b52f51`:
- `scripts/verify_win_rtx_ai_seg.py` — `+3/-2`
- `tests/test_verify_win_rtx_ai_seg.py` — `+41/-0`
- `tests/contracts/*` — **0 files changed** ✅

No other files touched.

## 2. Code review
| Site | Change | Assessment |
|---|---|---|
| `_default_probe_runner` (L604) | removed `"env": dict(env)` from kwargs; pass `env={**env, "PYTHONUTF8": "1"}` explicitly | New dict → caller's `env` Mapping is not mutated (the test asserts `"PYTHONUTF8" not in probe_env`). Offline keys (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `NO_ALBUMENTATIONS_UPDATE`) set by `_build_isolated_probe_env` are preserved. No duplicate `env` kwarg possible. |
| `_query_nvidia_smi_vram_mib` (L1188) | add `env={**os.environ, "PYTHONUTF8": "1"}` | Same behavior as before (the child previously inherited `os.environ` implicitly), now a copy plus UTF-8 mode. `os.environ` is not mutated. |
| `_query_gpu_compute_pids` (L1860) | same as above | Same. |

Safety gates are unchanged: `shell=False`, `check=False`, `encoding="utf-8"`, `errors="replace"`, timeouts (12 s probe / 5 s nvidia-smi), `CREATE_NO_WINDOW` creationflags on win32, and `except (OSError, SubprocessError) → None`. No logging or PHI surface was added. The fix does not weaken the zero-PHI or Windows gates.

New test `test_windows_readiness_strict_zero_findings_and_explicit_utf8_env` covers:
- the strict scanner returns 0 findings on this file;
- all 3 call sites receive `PYTHONUTF8=1`, `creationflags`, `shell=False`, `check=False` and the right timeouts;
- caller env keys are preserved and the caller dict is not mutated.

## 3. Verification run (macOS, repo `.venv`)
- `pytest -o addopts="" -q tests/test_verify_win_rtx_ai_seg.py tests/test_v2_63_windows_utf8_and_gpu_bootstrap.py tests/test_audit_v219.py` → **133 passed** (66 s)
- `scripts/check_windows_readiness.py --strict` → `Windows readiness: 347 files, 0 findings (strict)`, rc=0 ✅
- `scripts/check_portability.py` → `OK: 0 portability violations found.`, rc=0 ✅

## 4. Findings
- **P3-1 (process, not code):** the checklist named `tests/test_v2_63_windows_readiness_audit.py`, which does not exist. The real file is `tests/test_v2_63_windows_utf8_and_gpu_bootstrap.py`; I ran that one plus `tests/test_audit_v219.py`.
- **P3-2 (cosmetic):** in the probe path, `PYTHONUTF8=1` is now set twice, once in `_build_isolated_probe_env` (L579) and again at the call site. This is harmless and idempotent, and it makes the call site self-evidently compliant for the static scanner. No action needed.

## 5. Verification level
Static review plus pytest and strict scanners on macOS only. **Not run on Windows / RTX hardware.** That still has to be done on the workstation for DoD.
