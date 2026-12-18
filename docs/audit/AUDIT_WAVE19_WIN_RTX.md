# Independent Delta Cross-Audit — `team/WAVE19-WIN-RTX`

- **Auditor:** Google Gemini 4 (Independent Cross-Model Delta Auditor)
- **Branch / Worktree:** `team/WAVE19-WIN-RTX` (`/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-WAVE19-WIN-RTX`)
- **Audited Commit SHA:** `4e46ea74` (`4e46ea74678dcef2963f311d603a56fd282c762d`)
- **Base Commit (`main`):** `e754939a` (`e754939a323d13547b1bac225ada6937000f8ef5`)
- **Author under Audit:** Anthropic Claude Sonnet 5.5 High
- **Date:** 2026-12-18

## Verdict

- **Audited Commit SHA: 4e46ea74**
- **VERDICT: PASS**
- **Severity Summary:** `P0: 0 | P1: 0 | P2: 0 | P3: 3`

---

## 1. Diff & Scope Integrity (`main..4e46ea74`)

`git show --stat 4e46ea74`, `git diff main..4e46ea74`, and `git diff --check main..4e46ea74` confirm:
- **15 files changed (`+1036 / -52`):** 10 production/script files, 4 minimally adapted existing test files, 1 new regression test file (`tests/test_wave19_windows_rtx_hardening.py`, 732 lines).
- **ZERO `tests/contracts/` edits** (`git diff --name-only main..4e46ea74 -- tests/contracts/` returned empty).
- **`git diff --check main..4e46ea74`:** PASS (0 whitespace/conflict issues).
- **4 Adapted Existing Tests (ZERO assertion weakening):**
  - `tests/test_v2_165_windows_packaging_release_gate_and_security_p0_hotfix.py` (`+1/-1`): redirected `monkeypatch.setattr` from `release_gate.subprocess.run` to `release_gate.launcher.run_tree`.
  - `tests/test_v2_39_release_gate_and_canal_p2.py` (`+4/-4`): redirected 4 `monkeypatch.setattr` mocks from `subprocess.run` to `release.launcher.run_tree`.
  - `tests/test_v2_55_studio_shell_and_windows_hardening.py` (`+1/-0`): added `monkeypatch.setattr(smoke_bundle.launcher, "run_tree", fake_run)` alongside `subprocess.run`.
  - `tests/test_v2_59_windows_rtx4070_hardening.py` (`+4/-1`): updated expected `creationflags` in `test_win3_windows_taskkill_and_creationflags` to `_WIN_CREATE_NEW_PROCESS_GROUP | _WIN_CREATE_NO_WINDOW`.
- **ZERO weakened security, PHI, reparse, or clinical gates.**

---

## 2. Adversarial Verification of Every Fix

Executed via `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python` (`Python 3.14.6`) and headless `/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer` (`Python 3.9.10`) importing directly from worktree `AUDIT-WAVE19-WIN-RTX`:

### P0-1 / P2-2 / P2-5 — `scripts/setup_windows_nnunet_gpu.ps1`
- **Encoding & line endings:** Pure ASCII (`non_ascii=0`), CRLF (`crlf=313`, `lone_lf=0`), no UTF-8 BOM.
- **Zero embedded double quotes in PowerShell `-c` payloads:** `$ProbeCode` uses a literal here-string (`@' ... '@`) with **`0` `"` characters** and strips CR (`$ProbeCode.Replace([string][char]13, '')`) before calling `& $VenvPython -X utf8 -c $ProbeCode 2>&1`. All `-c` calls in `.ps1` contain `0` embedded double quotes.
- **No silent stderr swallowing & path-free diagnostics:** Temporarily switches `$ErrorActionPreference = 'Continue'` inside `try/finally`, captures `2>&1`, filters `[System.Management.Automation.ErrorRecord]` before `ConvertFrom-Json`, records `$LASTEXITCODE`, and emits path-free failure diagnostics (`CUDA probe failed (probe exit=$ProbeExit)` / `CUDA probe output could not be parsed (probe exit=$ProbeExit)`).
- **Ancestor reparse-point chain check (`Test-ReparseInChain`):** Resolves full path via `[System.IO.Path]::GetFullPath` and walks up to 64 parent directories via `Split-Path -LiteralPath $cur -Parent`, failing closed in both bootstrap (`if (-not $CheckOnly)`) and read-only verification (`$CheckSegHomeLinkFree` gates both `$VenvPython` probe execution and `$OverallOk`).
- **Live `$ProbeCode` execution against mocked `torch.cuda`:**
  - `RTX 3060 sm_86 in cu124` → `arch='sm_86', gpu_arch_supported=True` (PASS)
  - `RTX 4070 sm_89 in cu124` → `arch='sm_89', gpu_arch_supported=True` (PASS)
  - `GTX 1080 sm_61 old arch (< 7.5)` → `arch='sm_61', gpu_arch_supported=False` (FAIL-CLOSED)
  - `RTX 5090 sm_120 missing from wheel` → `arch='sm_120', gpu_arch_supported=False` (FAIL-CLOSED)
  - `CPU-only torch` → `arch='', gpu_arch_supported=False` (FAIL-CLOSED)

### P1-1 — `launcher.run_tree`, `scripts/run_release_gate.py`, `scripts/windows_smoke_bundle.py`
- **Hardened Popen configuration:** Explicit `shell=False`, `stdin=subprocess.DEVNULL`, `PYTHONUTF8=1` always enforced (verified even when caller omits it from `env`), `CREATE_NEW_PROCESS_GROUP` on `win32`, `start_new_session=True` on POSIX.
- **Timeout & orphan grandchild elimination:** Adversarial probe spawning a child + 60s pipe-holding grandchild timed out promptly (`dt=1.13s` for `timeout=0.6s` + `0.5s` grace) with grandchild PID `33851` confirmed dead (`alive=False`).
- **Bounded pipe draining (no deadlock / no OOM):** Adversarial 25 MiB stdout probe completed cleanly without pipe deadlock and capped retained output at exactly `16,777,216` bytes (`8 MiB` head + `8 MiB` tail).
- **Zero PHI/path echo leaks on timeout/error:** Verified `run_release_gate._run` returns `{"step": name, "status": "timeout"|"launch_error"}` and `windows_smoke_bundle` returns `_sanitize_preflight_payload({})` / fixed status dicts with no raw stdout/stderr/paths.

### P1-2 — `case_store.py`, `mesh_io.py`, `dicom_write.py`, `mesh_io_step.py`
- **All 6 publish sites converted (`0` raw `os.replace(` calls remaining):**
  - `ivn/case_store.py:465` (1 site)
  - `ivn/mesh_io.py:1277, 1293, 1398` (3 sites)
  - `ivn/geom/dicom_write.py:79` (1 site)
  - `slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py:1231` (1 site)
- **`case_store._atomic_write_json` temp cleanup:** Verified `0` leftover `.tmp.<pid>` files when `atomic_replace_with_retry` raises `PermissionError` (and covered for `KeyboardInterrupt`/`BaseException`).
- **Dual-runtime (`Python 3.14.6` + headless `PythonSlicer 3.9.10`) compatibility:** Verified `ivn`, `ivn.atomic_io`, `ivn.case_store`, `ivn.mesh_io`, `ivn.geom.dicom_write`, `ImplantVNLib.logic.launcher`, and `ImplantVNLib.logic.mesh_io_step` all import cleanly from the worktree under `PythonSlicer 3.9.10`, and end-to-end `WinError 32` retry injection succeeded across all 5 write paths (`15` `os.replace` attempts = `5` writes × `3` attempts).

### P2-1 — `ivn/seg_runner.py`
- `_WIN_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)` combined as `_WIN_CREATE_NEW_PROCESS_GROUP | _WIN_CREATE_NO_WINDOW` on `sys.platform == "win32"`; POSIX path retains `start_new_session=True` without `creationflags`.

### P2-3 & P2-4 — `launcher.py` & `scripts/Launch_ImplantVN.bat`
- **Encoding & line endings (`Launch_ImplantVN.bat`):** Pure ASCII (`non_ascii=0`), CRLF (`crlf=323`, `lone_lf=0`), no UTF-8 BOM.
- **Slicer `>= 5.8` & stable-first ranking:** Verified `5.6.2` / `5.7.0` / `5.7.9` rejected (`None` when alone), preview `5.9.0-2026-01-01` selected only when no stable `>= 5.8` exists, and stable `5.8.1` outranks `5.9.0-2026-01-01` in both `launcher.find_slicer` and `Launch_ImplantVN.bat` `:candidate`.
- **Drive-root `--bundle-dir X:\` normalization:** `:trim_trailing_backslash` + `:drive_root_dot` strips excess trailing backslashes and converts `X:\` → `X:\.` before quoting `"%ARG_BUNDLE_DIR%"`, preventing MSVCRT argv quote-escaping without breaking cmd.exe parsing.

---

## 3. Verification Gates & Test Outputs

| Gate / Command | Runtime | Exact Output |
|---|---|---|
| `.venv` pytest (`-n 2 -q` on `test_wave19`, `test_v2_59`, `test_v2_63*`, `test_v2_26*`, `test_v2_165*`, `test_v2_39*`, `test_v2_55*`, `test_v2_127*`) | `.venv` Python `3.14.6` | **`301 passed, 16 warnings in 111.18s (0:01:51)`** |
| Headless `PythonSlicer` imports + WinError 32 end-to-end retry probe | `PythonSlicer 3.9.10` (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`) | **7/7 worktree imports OK; `total os.replace calls=15 (5 writes x 3 attempts)` PASS** |
| Headless `PythonSlicer` pytest (`-o addopts="" -q tests/test_wave19_windows_rtx_hardening.py -k "p1_2 or atomic or mesh_io or case_store or dicom"`) | `PythonSlicer 3.9.10` | **`10 passed, 23 deselected in 6.70s`** |
| Python 3.9 AST parse (`feature_version=(3, 9)`) on all 13 modified `.py` files | Python `3.14.6` `ast.parse` | **PASS (13/13 `.py` files OK)** |
| `scripts/check_portability.py` | `.venv` Python `3.14.6` | **`OK: 0 portability violations found.`** |
| `scripts/check_windows_readiness.py --strict` | `.venv` Python `3.14.6` | **`Windows readiness: 342 files, 0 findings (strict)`** |
| `scripts/dibix_windows_package_check.py` | `.venv` Python `3.14.6` | **`PASS` (`Launchers: 4/4`, `Entrypoints & Branding: 15/15, branding_ok=True`)** |
| `scripts/run_release_gate.py --quick --json` | `.venv` Python `3.14.6` | **`{"ok": true, "steps": [{"step": "check_portability.py", "status": "passed"}, {"step": "check_windows_readiness.py", "status": "passed"}, {"step": "check_wp_gate.py", "status": "passed"}]}`** |
| `git diff --check main..4e46ea74` | `git` | **PASS (exit 0, clean)** |

---

## 4. Non-Blocking Observations (`P3` Only)

- **P3-1 (Cosmetic log wording in `scripts/setup_windows_nnunet_gpu.ps1:160`):** Bootstrap output line still prints `Recommended RTX 4070 (sm_89) wheel commands:` even though the header and readiness summary now cover `RTX 3060/4070`. Purely cosmetic; the `cu124`/`cu121` commands apply to both GPUs.
- **P3-2 (Test-harness portability quirk if running POSIX smoke timeout tests under macOS `PythonSlicer`):** `test_p1_1_smoke_bundle_slicer_timeout_kills_tree_and_returns_promptly` emits `#!<sys.executable> -S` as a fake Slicer binary. Under macOS `PythonSlicer`, `sys.executable` resolves to `python-real`, which exits immediately before writing `pids.txt` when `launcher.build_environment()` strips `PYTHONHOME`. Does not affect `.venv` test runs (301/301 passed) or production `Slicer`/`Slicer.exe` launches.
- **P3-3 (Theoretical race in `launcher._BoundedCollector.text()` if a detached descendant survives drain):** In `slicer/ImplantVN/ImplantVNLib/logic/launcher.py:234`, if a descendant escapes process-group termination and keeps writing beyond `_RUN_TREE_DRAIN_SECONDS`, `collector.text()` reads `self.head + self.tail` without a lock while the daemon reader thread is still active. Negligible in practice under CPython GIL and tree-kill; non-blocking.

---

## 5. Verification Tier Disclaimer

- **Verified by this audit:** Static analysis (Py 3.9 AST, portability, strict Windows readiness, Windows package check, `run_release_gate --quick`), diff/contract integrity inspection, adversarial probes and mocked `win32` / PowerShell 5.1 / MSVCRT argv simulations on macOS (`.venv` Python `3.14.6`), and headless `PythonSlicer 3.9.10` import & atomic-replace execution on macOS.
- **NOT verified by this audit:** Real Windows 10/11 hardware, native Windows PowerShell 5.1, `cmd.exe` batch execution, `taskkill.exe /T /F`, interactive `Slicer.exe` GUI, or real NVIDIA RTX 3060 / RTX 4070 CUDA GPU execution and clinical validation. Those require smoke verification on an actual Windows RTX workstation.
