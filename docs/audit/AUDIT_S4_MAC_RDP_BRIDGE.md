**VERDICT: PASS** — R2 re-audit of `S4-MAC-RDP-BRIDGE` at `c1b6bfbc`

**P0 0 / P1 0 / P2 0 / P3 6.** Verification tier: **`UNVERIFIED_ON_WINDOWS_AND_LIVE_RDP`**. Both P2 findings from R1 are fixed and my original probes now pass.

**Diff check**
- `git diff b2a8e875..c1b6bfbc` touches only `mac_rdp_bridge.py` and `test_s4_mac_rdp_bridge.py` (+66/−21).
- Against `main @ 30fe1d2a` the WP is still exactly the 10 authorized files.
- HEAD is still `c1b6bfbc` and `git status` is unchanged (only the builder's untracked `DONE.md`). I deleted `/tmp/s4r2`.

**P2-1 (stuck Ctrl/Shift) — fixed**
- `MacRdpDesktop.key` now registers each key-up in an `ExitStack` right after its key-down is posted. All key-ups are sent in reverse order in a `finally`, and every one still runs if an earlier one raises.
- `Native.key` now checks the deadline only before key-downs.
- Probe: Ctrl+Z and Shift+Tab, each aborted by occlusion, `KILLED`, deadline, or a failing release, after the 1st and after the 2nd key-down. **16/16 PASS.**
  - Every key that went down came back up, in reverse order, with the modifier released last.
  - No Command flag `0x00100000` and no `0x36`/`0x37` key codes.

**P2-2 (scroll ABI) — fixed**
- The prototype now declares the fixed 4th argument: `("CGEventCreateScrollWheelEvent", p, p, u, u, ct.c_int32)`.
- Probe (events created and read back, never posted), using the real `Native._bind_functions` prototypes:

| Runtime | Requested ticks | Delivered | Result |
|---|---|---|---|
| `.venv` arm64 3.14.6 | 3, −5, 7, 20, −20 | 3, −5, 7, 20, −20 | OK (R1 delivered 0/0/0) |
| x86_64 | 3, −5, 7, 20, −20 | 3, −5, 7, 20, −20 | OK |

**Tests and gates**

| Check | Result |
|---|---|
| `.venv` pytest, 4 files | 332 passed |
| PythonSlicer 3.9.10 x86_64, UTF-8, S4 ×2 + S3-PKG-4 | 322 passed |
| `/usr/bin/python3` import of `doctor_agent_mcp` | stdlib only; no numpy or `ivn` |
| `check_portability` | 0 violations |
| `check_windows_readiness --strict` | 381 files, 0 findings |
| `check_wp_gate --wp S4-MAC-RDP-BRIDGE --base main` | OK |

PythonSlicer ships without pytest, so again I ran it with pytest 8.4.2 and pluggy 1.6 copied from the uv cache into a `/tmp` folder.

**The 6 P3s from R1 are unchanged; none blocks the merge:**
1. Double-click probably arrives in the guest as two single clicks.
2. `click_element` always returns `STALE_SNAPSHOT` on labels that were redacted or truncated (fails safe).
3. The approval word check misses full-width and Cyrillic look-alike letters.
4. One click may not fit in the 15 s deadline, and preflight measures only `list_windows` p95.
5. The Swift helper requires the AX and ScreenCaptureKit window frames to match exactly.
6. The bridge can start serving without an interactive preflight having passed.

Items 1, 4 and 5 should go on the Day-1 checklist.

**Not run:** real Windows; live Windows App/RDP; real ScreenCaptureKit or Vision OCR; `swiftc` compile; real AX hit-test and event posting; TCC prompts; the interactive 3-channel kill test; Day-1 checks for Ctrl+Z, p95 and `exports remaining`; packager ZIP rebuild. No clinical acceptance.

---

# R1 Audit Detail (b2a8e875)

**VERDICT: HOLD**

**P0 0 / P1 0 / P2 2 / P3 6.** Verification tier: **`UNVERIFIED_ON_WINDOWS_AND_LIVE_RDP`**. HEAD is still `b2a8e875` and `git status` is unchanged (only the builder's untracked `DONE.md`). I deleted my `/tmp` probes and the `/tmp` pytest site. One side effect: my first `.venv` pytest run rewrote existing git-ignored `__pycache__/*.pyc` files at 20:13; no tracked file changed.

**Not run:** real Windows; live Windows App/RDP; real ScreenCaptureKit or Vision OCR; `swiftc` compile; real AX hit-test, `CGEventPost`/`CGEventPostToPid` or TCC prompts; the interactive 3-channel kill test; Day-1 checks for Ctrl+Z, p95 and `exports remaining`; `real_lower`/`real_upper` (this WP has no geometry); `package_windows_handoff.py` ZIP build. No clinical acceptance.

## Findings

**P2-1 · A kill or abort in the middle of a key combo leaves Ctrl or Shift held in the guest.** `scripts/win_doctor_agent/mac_rdp_bridge.py:649-666` and `:440`
- `MacRdpDesktop.key` calls `self._ready()` before every event, key-ups included. `Native.key` also calls `shared._check_deadline()` before every post.
- So `KILLED`, `MODAL_OR_OCCLUDED_WINDOW` (for example a banner appearing) or `UIA_TIMEOUT` after the Ctrl-down never sends Ctrl-up.
- Probe result: in both cases the only event sent was `[(59, True, 0x40000)]`. The guest keeps Ctrl pressed, so the operator's next clicks or scrolls become Ctrl+click or Ctrl+scroll.
- The mouse path already sends releases unconditionally (`:458`, `:638`), and the Windows bridge sends each combo as one atomic `SendInput`. So this is a Mac-only regression in the kill path.
- Fix: send pending key-ups in a `finally`, without `_ready` or the deadline check. Add a test that kills after the modifier-down.

**P2-2 · `scroll` uses the wrong calling convention on Apple Silicon.** `mac_rdp_bridge.py:301` and `:448`
- The prototype `("CGEventCreateScrollWheelEvent", p, p, u, u)` leaves out the fixed `int32 wheel1` parameter, which is then passed as an extra `ct.c_int32(ticks)`.
- On arm64, ctypes passes extra arguments the variadic way, on the stack, but CoreGraphics reads `wheel1` from a register.
- Create-only probe (events never posted), reading `kCGScrollWheelEventDeltaAxis1`:
  - `.venv` arm64 3.14.6: requested 3/−5/7, got **0/0/0**.
  - Same binary under x86_64: 3/−5/7 correct.
- The playbook runs the bridge with `.venv/bin/python`, which is arm64. On that runtime `scroll` is silently a no-op or an undefined amount. The tests miss it because they use a fake `Native`.
- Fix: declare the fourth argument as `ct.c_int32` and add a real-ctypes create-only test.

**P3 (none of these block)**
1. **Double-click probably arrives as two single clicks.** Between the two clicks the code runs `_guard`, which does a full `_stable` refresh (2 captures, ≥300 ms, OCR), plus a hash capture. That likely exceeds the guest's double-click time. `win_desktop_bridge.py:719-725` with `mac_rdp_bridge.py:636-647`. Check on Day-1.
2. **`click_element` always returns `STALE_SNAPSHOT` for some labels.** If a label has 4 or more digits or is longer than 64 characters, the snapshot name was redacted to `[NUM]` or truncated, so it never matches live OCR. This fails safe. `win_desktop_bridge.py:78-82` against `mac_rdp_bridge.py:109`.
3. **`folded()` has no NFKC step.** `ＡＰＰＲＯＶＥ`, Cyrillic `Аpprove` and `Ｄｕｙệｔ` pass `approval()`. This is outside the spec, OCR rarely produces these, and Q3 plus the human gate are the backstop. `__init__.py:47-52`.
4. **The 15 s deadline may be tight.** One `click_element` costs about 5 stable refreshes (about 10 helper runs, including 4 or more accurate Vision OCR passes) plus 1.2 s of sleeps. Preflight only measures `list_windows` p95, so N3 should also measure one click. `mac_rdp_bridge.py:567-577, 688-693, 735-740`.
5. **The Swift helper requires an exact float match `$0.frame == frame`** between the AX bounds and the ScreenCaptureKit window frame. Any rounding difference would make every capture fail as occluded. `mac_rdp_bridge.py:161`. Check on Day-1.
6. **The serve path does not require a passed interactive preflight.** The 3-channel kill test is enforced only by the playbook. `mac_rdp_bridge.py:771-780`.

## Lock-by-lock table

| Lock | Result | Evidence |
|---|---|---|
| Scope | PASS | `git diff 30fe1d2a..HEAD --name-only` gives exactly the 10 authorized files. Nothing under `ivn/`, `slicer/`, `tests/contracts`, `requirements.txt`, the packager or `bsr_windows_capture.py`. |
| C1 | PASS | `doctor_agent_mcp.py:133-146` loads ctypes lazily and refuses if either grant is True or a lookup fails. Run for real on this host: `POLICY_DENIED`, exit 2. `/usr/bin/python3` 3.9.6 import loads only stdlib plus the package. |
| C2 | PASS | All duck-typed methods present, plus `allow_window` and `in_kill_corner`. `floor(pt*s)` ↔ `(px+0.5)/s`. 7-key metadata. |
| C3 | PASS | `_guard` runs live OCR via `refresh`. Two `64×40` frames, 0.3 s apart, max diff ≤8. Fast hash before mouse-down (`:639`). Folded label plus centre within 0.5·h. 400 ms wait after input. |
| C4 + N1 | PASS | `visible()` checks frontmost bundle, focused-window pid, `AXFullScreen`, bounds, single screen, canvas rect, and `CFEqual` on every point. Called at each drag step and in `_ready`. |
| C5 + N2 | **PASS with P2-1** | `CGEventPostToPid`, source `-1`, flags only Control/Shift. No `0x00100000`, `0x37` or `0x36` anywhere. Ctrl+Z unchanged screen gives `INPUT_FAILED`. Playbook item 7. |
| C6 | PASS | Blocked in three places (`_input`, `OCR.inspect`, `key`). Probe: no key events sent. |
| C7 / Q5 | PASS | Regex matches the spec. Only `kVK_ANSI` codes. Arabic digits, U+2212 minus, `0x1`, `1,2,3` rejected. `TISCopyCurrentKeyboardInputSource` checked in preflight and at startup. |
| C8 / Q2 | PASS | Role recomputed every frame, BSR veto. The Swift helper re-checks before returning any pixels. An unclassified frame raises `OCCLUDED` and returns no pixels. |
| C9 | PASS | Probe: BSR in `uia_only` gives no `png_base64` and the helper is never asked for `bsr` mode. Pixels only via `_evidence`. |
| C10 / Q4 | PASS | Corner is 8 pt. STOP file, `0xE0000` mask. A 70 ms chord tap latched `KILLED`. Display-border check gives `POLICY_DENIED`. |
| C11 + N3 | PASS (static) | `xcode-select -p`; swiftc flags as specified; top-level `await`; `timeout=8`/`180`; `PYTHONUTF8` is the last env key; p95 printed. Not compiled. |
| C12 | PASS | Screen-locked flag, console flag, loginwindow and ScreenSaver bundles. |
| C13 | PASS | No `/Applications` strings or other trimmed tokens. Bundle id from `NSRunningApplication`. Native libraries loaded lazily. |
| C14 | PASS | `TOOL_TIMEOUT=15.0`, single worker plus future timeout, client `timeout=25`. Mouse releases are exempt from the deadline; key-ups are not (P2-1). |
| C15 / Q1 + N4 + N5 | PASS | 37 approval/credit strings all blocked (including `Du\u200byệt`, `Ðã ký`, `ApprovePlan`, `✓ Duyệt và xuất (qua cổng duyệt)`, `✓✓ …PDF`). 15 benign labels allowed (`Đăng ký`, `Kỳ hạn`, `✓ Xuất báo cáo PDF (qua cổng duyệt)`, the Step-08 title variants). |
| Q3 | PASS | Zone formula matches. Using the real grid at `main_shell.py:1212-1224`, at 1x and 2x, the approve cell is blocked with any one anchor dropped (4 cases), and "Đánh dấu đã sửa" stays clickable. |
| Q6 | PASS | AX hit-test at window centre gives `content_rect`. Otherwise `observe_only` with the 28 pt crop. |
| TRIM 1–10 | PASS | grep finds none of the trimmed tokens. |
| P3-1 … P3-8 | PASS | Control types `{50004,50016,50003}`; `interactive_cond` with `getattr` fallback; `COMError`; focus retry 5×30 ms; `SO_EXCLUSIVEADDRUSE` and `type(httpd) is HTTPServer`; STOP check at startup; atomic `0600` token and `0700` folder; non-dict guard; `python -O` PNG raises `UNSANITIZED_PNG`. |
| N6–N9 | PASS | Trace rows have exactly 11 keys and mode `0600`. Unknown tool → `null`. No PHI or free text in the file. A symlinked or read-only trace gives `BENCHMARK_FAILED`; later calls are blocked and resume is refused. |
| N10–N12 | PASS | Supervisor probes 14/14: extra keys, unknown tool, PHI, NaN, bool-as-int, `ok`/`error_code` mismatch, PHI notes, output inside the repo and token env are all rejected. Notes never appear in the dossier, which has no host paths. Playbook covers Role-2 isolation. |
| N13 | PASS | `len(sources) == 6` with `feature_version=(3, 9)`. The builder reports the 2 new files are in the ZIP; I did not rebuild it. |

## Test and probe counts

| Run | Result |
|---|---|
| `.venv` 3.14.6 arm64, 4 test files | **323 passed** |
| PythonSlicer 3.9.10 x86_64, UTF-8, S4 ×2 + S3-PKG-4 | **313 passed** |
| `check_portability` | 0 violations |
| `check_windows_readiness --strict` | 381 files, 0 findings |
| `check_wp_gate --wp S4-MAC-RDP-BRIDGE --base main` | OK |
| Adversarial probes | About 115 checks. 2 failures, both P2-1. The scroll ABI probe found P2-2 (arm64 3/3 wrong, x86_64 3/3 correct). |

PythonSlicer ships without pytest, so I ran it with pytest 8.4.2 and pluggy 1.6 from the uv cache in a `/tmp` site.

Fixing P2-1 and P2-2, each with a regression test, should be enough to re-audit for PASS. The P3s can go to the Day-1 checklist.