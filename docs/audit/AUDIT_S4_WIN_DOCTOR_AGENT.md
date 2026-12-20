# Audit report: `S4-WIN-DOCTOR-AGENT @ 9cc6a8e0` (base `main @ 9aa6e5d4`)

**Auditor:** Independent Step 5, Claude Opus 5.5 High · 2026-12-20 · read-only. No tracked files were changed. `git status` is clean, HEAD is still `9cc6a8e0`, and `/tmp/s4probe` has been removed.

## VERDICT: **`PASS`** with **P0 0 / P1 0 / P2 0 / P3 8**

**Verification tier: `UNVERIFIED_ON_WINDOWS`.** Every result below comes from macOS with mocked Win32/UIA, plus the real loopback HTTP server and the real stdio MCP. None of these were exercised:
- real `user32`/`gdi32`/`dwmapi` calls
- `comtypes` UIA against Qt or Blue Sky Plan
- `SendInput`, RDP/UIPI behaviour, `SetForegroundWindow`, or the SSH tunnels

The Day-1 rented Windows RTX + Blue Sky Plan test is still required. This is not a clinical acceptance.

---

## 1. Scope and diff purity: PASS
`git diff 9aa6e5d4..9cc6a8e0 --name-only` lists exactly the 10 authorized files (2131 insertions, 0 deletions). It touches nothing in `ivn/`, `slicer/`, `tests/contracts/*`, `requirements.txt`, `package_windows_handoff.py`, `bsr_windows_capture.py`, `benchmark_vs_bsr.py` or `doctor_qa_e2e.py`.

## 2. Test and gate evidence (run independently)
| Run | Result |
|---|---|
| `.venv` pytest (`-o addopts=""`, worktree `PYTHONPATH`): `test_s4_win_doctor_agent.py` + `test_s3_pkg_4_windows_handoff_packager.py` + `test_s3_pkg_repo_readiness.py` | **146 passed** in 8.3 s |
| Rosetta `PythonSlicer 3.9.10 x86_64` (`env -i`, CLT `PATH`, UTF-8, `PY_CACHED=/private/tmp/audit_qa_hyg_pt39`), with `ivn.__file__` confirmed to be this worktree: S4 + S3-PKG-4 | **136 passed** in 11.6 s |
| `check_portability.py ivn slicer scripts` | 0 violations |
| `check_windows_readiness.py --strict ivn slicer scripts` | 379 files, 0 findings |
| `check_wp_gate.py --wp S4-WIN-DOCTOR-AGENT --base main` | PASS |
| System `/usr/bin/python3` 3.9.6 importing `doctor_agent_mcp` | Pulls in no numpy, ivn, comtypes, requests, `urllib.request`, LLM SDKs, PIL or pywinauto |

The handoff note reported 145 and 135. Both counts are one higher here because `test_real_tracked_repository_smoke` now runs on a clean tree, which matches the note.

## 3. Adversarial probes in `/tmp`: 0 failures out of 80 checks
- **Approval guard (C2/N1).** Allowed: `Design`, `Blue Sky`, `assign`, `Skype`, `Signal`, `Kyoto`, `Approach`, `Designer`, `Assignment`. Blocked: `Duyệt`, `Phê duyệt`, NFD `Duyệt`, `Approve`, `&Approve`, `Ký xác nhận`, `Sign`, `Sign-off`, `Đã ký`, `Bác sĩ duyệt`, `Xác nhận`, `PHÊ DUYỆT KẾ HOẠCH`.
- **Real DIBIX labels.** `Duyệt (Approve)`, `Duyệt bước này` and `Ký và ghi đánh giá định tính` are all blocked.
- **Guard coverage.** A focused approval control blocks `type_text " "`, `Enter` and `Space` before any key event is sent. Clicking an unnamed child of an `Approve` parent is blocked before any mouse event.
- **HTTP (C6/C7/R1).**
  - 403 for Host `evil.com`, Host `127.0.0.1.evil.com`, a duplicate Host header, a missing Host header, `Origin: null`, `Referer`, `Sec-Fetch-Site`, and lowercase `sec-fetch-mode`.
  - 401 for no token, wrong token, short token, missing `X-IVN-Bridge`, a duplicate `Authorization` header, and lowercase `bearer`.
  - `OPTIONS` returns 405. A `text/plain` POST, `Transfer-Encoding: chunked`, a non-dict body and an extra body key each return 400.
  - `/v1/health` returns 200 only with auth. `get_protocol` over HTTP is refused.
  - `list_windows` through the real `Client` returns no titles.
- **Token handling.** `--token`, `--token=` and the abbreviation `--tok` are rejected on both the MCP and bridge sides with `INVALID_ARGUMENTS` and no echo of the value. A `--token-file` with mode 0644, 0640, 0400 or 0700 is rejected, as are a symlink and a file over 514 bytes; a 0600 file is accepted.
- **Vision policy (R5/N3).** `operator_som_allowed` is denied when the reference is missing or blank, when the confirmation is `yes-phantom`, when stdin/stdout is not a TTY, and for any unknown policy. It is allowed only with both gates. Under the default `uia_only`, a BSR `screenshot_som` returns no `png_base64` and captures 0 pixels.
- **MCP stdio.** Notifications get no reply (ids returned are exactly 1–6). `tools/list` returns 13 tools. Bad arguments return `isError: true` with `INVALID_ARGUMENTS`. An unknown method returns -32601.
- **PNG (C9/S1).** Random-noise images at 100×160, 1080p and 4K go through `annotate`. Each result satisfies `_clean_png(png) == png`, has no `tEXt` chunk, and stays under 3.5 MB (largest 3.46 MB at 1440×810). `clean_png` also round-trips.
- **C8.** `Benchmark(<repo>/outputs/...)` fails with `OUTPUT_INSIDE_REPOSITORY` and nothing is created.

## 4. Lock-by-lock check (code read line by line)
- **C1: PASS.** Tier 0 uses pure `ctypes` for top-level windows only, with no hand-built `IUIAutomation` vtables. Tier 1 uses `comtypes.client.GetModule("UIAutomationCore.dll")` and is pinned as `comtypes==1.4.8` in `requirements-win-agent.txt` and listed as MIT in `THIRD_PARTY.md`. Tier 2 is observe-only: `_input` raises `UIA_REQUIRED_FOR_INPUT`, and this also covers `focus_window`.
- **C2/N1: PASS.** `_guard` runs `GetFocusedElement` plus `ElementFromPoint` up to 3 ancestors, before and after `move`, for click, double-click, drag endpoints and scroll. It also runs for `Enter`/`Space` and for every character typed by `type_text` / `clear_first`. Matching uses NFC, casefold, `đ→d`, combining marks stripped, and `\b` token boundaries. Some lexicon gaps remain (P3-1).
- **C3: PASS.** `GetWindowTextW` is used only to feed `_auth` and is never returned. Element names go through `has_explicit_phi_text` / `has_dicom_numeric_tag` and become `[REDACTED]`; runs of 4 or more digits become `[NUM]`; names are capped at 64 characters.
- **C4: PASS.** `QueryFullProcessImageNameW` result is reduced with `PureWindowsPath(...).name` and checked case-insensitively against `SlicerApp-real.exe`, `BlueSkyPlan.exe` and `BlueSkyPlan4.exe`.
- **C5: PASS.** `OpenInputDesktop(0x0101)` returns `DESKTOP_LOCKED`. `TokenElevation` returns `TARGET_ELEVATED` and fails closed if the token cannot be read. The playbook says to run from interactive RDP PowerShell, not SSH, and to keep RDP open.
- **C6/C7/R1: PASS.** Single-threaded `HTTPServer` on `127.0.0.1`. Token compared with `hmac.compare_digest`, minimum 32 characters, on all endpoints. The Mac side uses a direct `http.client.HTTPConnection` with no proxy or redirect handling, an 8 MB cap, and the `0600` / no-symlink / owner-uid / O_NOFOLLOW checks on the token file.
- **C8/N2/N5: PASS.**
  - BSR timings go through in-process `capture.main(["step", ..., "--elapsed-s", ..., "--screenshot", tmp])`; the temp file is created with `xb` and unlinked in `finally`.
  - DIBIX timings go to `dibix.csv` with columns `step,dibix_seconds`.
  - `notes_token` is either empty or passes `validate_pseudonymous_id`.
  - The friction and inventory logs use closed enums and are re-validated together with existing rows.
  - `scrub_host_paths` is not imported.
- **C9/S1: PASS.**
  - `_dpi` (`SetProcessDpiAwarenessContext(-4)`) is the first statement in `main()`, with fallbacks.
  - `DwmGetWindowAttribute(9)` is used for frame bounds.
  - Input uses `SetCursorPos` plus `SendInput` in physical pixels.
  - BGR→RGB, box filter, `[n]` marks, `A1..H8` grid and zlib PNG are numpy-only, with no Pillow and no PNG decoding.
- **C10/S4: PASS.**
  - No `F1` or `Ctrl+S` in the hotkey list.
  - The kill switch has three triggers: the 8×8 corner (the agent never moves into it), a `STOP` file, and `Ctrl+Alt+F12`. Once triggered it stays killed.
  - A foreground `#32770` dialog or owned popup yields before any tree or pixels are read.
  - Stuck detection is a 16×16 aHash with a 3-strike yield, plus a limit of 2 picks per pixel.
  - Snapshots are capped at 8 and expire after 30 s or when the window rect changes.
- **R5/N3: PASS.** See the vision-policy probes in section 3.
- **MCP framing: PASS.** Newline-delimited JSON-RPC 2.0 in UTF-8. Only protocol messages go to stdout; logs go to stderr.
- **Q4/N4: PASS.** The handoff note's title says `UNVERIFIED_ON_WINDOWS`. The playbook covers the `-R` fallback, which needs Mac `sshd`, binds `127.0.0.1` only and is checked with `lsof`.

## 5. Findings

**P0:** none. **P1:** none. **P2:** none.

**P3 (none of these block the merge; fix in a follow-up or check on Day-1):**
1. **Approval lexicon over- and under-matches.**
   - *Missed:* `Approval`, `Approves`, `Approving`, `Signed`, `Signature`, `SignOff`, `ApprovePlan`, `Approve_Plan`, `Confirm`, `Finalize`, `Chốt kế hoạch`, zero-width-split `Du​yệt`, and `Ð` (U+00D0). No current DIBIX approval control uses these words.
   - *Wrongly blocked:* `ky` also matches `đăng ký` (registration), so the step-04 button `Chạy đăng ký toàn cục (Bản nháp)` and the `reg_panel` checkbox are blocked. `Xuất báo cáo PDF (qua cổng duyệt)` and `Kỳ hạn` are blocked too.
   - Both errors fail safe, but steps 02, 04 and 09 will be forced into human-assisted mode, and that skews the benchmark.
2. **`Enter` in a focused edit field can trigger a default button.** The guard only checks the focused element and its ancestors, not a dialog's default button. Owned popups and `#32770` dialogs are already rejected, so the remaining risk is low.
3. **UIA scan limits.** `FindAllBuildCache` only inspects the first 80 descendants in tree order, under a 1.5 s deadline. On the deep Qt trees of Slicer and Blue Sky Plan this will probably miss the module-panel controls, or hit `UIA_TIMEOUT` and yield. A password field beyond element 80 is not caught by the tree scan, though the point and focus guards still catch it.
4. **`Automation.__init__` does not catch `_ctypes.COMError`.** A COM failure crashes the bridge at startup with a traceback instead of falling back to observe-only. No secret is exposed because the token has not been created yet.
5. **`SetForegroundWindow` will likely be refused** by the Windows foreground lock when called from the console process. `focus_window` would then return `INPUT_FAILED` and not yield.
6. **`HTTPServer.allow_reuse_address = True` sets `SO_REUSEADDR` on Windows.** A malicious process running as the same user could bind the same port and see the Bearer token. Such a process could already do more damage another way.
7. **Two restart problems in the playbook flow.**
   - The playbook says to restart the bridge after each kill test but never says to delete `$out\STOP`. Confirmed by probe: a new bridge on the same out-dir is killed immediately.
   - With `--save-token`, a restart fails because the token file is opened with `open("x")` and already exists.
8. **Minor robustness nits.**
   - If the bridge returns a non-dict `screenshot_som` result, the MCP replies with -32700 "Parse error" and id null instead of an `isError` tool result. It does not crash.
   - `_png` relies on an `assert` for the clean-PNG check, which `python -O` strips out.
   - `type_text` with 120 characters plus the per-character guards may exceed the client's 12 s timeout. The bridge would then finish typing after the client has reported `BRIDGE_UNAVAILABLE`.

**Day-1 Windows checks still required:** exe names; UIA on Qt and Blue Sky Plan (item 3); RDP/UIPI; `SetForegroundWindow` (item 5); GDI `BitBlt` at 125/150% scaling; `SendInput`; the `-L`/`-R` tunnels; and all three kill triggers.