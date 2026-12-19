# AUDIT — S3-WIRE-2-AUTOSAVE-RECOVERY-UI (Step 5 independent cross-ecosystem audit)

- **Auditor:** Claude Opus 5.5 (High · max5x), separate session from the author; read-only on source and tests.
- **Audited SHA:** `88f6a065d103e720101225b9d3ad7c398eac30d5` (base `c89d7d09`)
- **Date:** 2026-12-19
- **Verification level:** offline pytest with fake Qt plus a real `ivn.session_autosave` disk I/O round-trip (including the `real_lower`/`real_upper` sample bundle tests in the WP test file). **This was not run in PythonSlicer GUI, not run on Windows, and has no clinical sign-off.**

## VERDICT: **PASS** — P0: 0 · P1: 0 · P2: 2 · P3: 4

---

## 1. Scope and hygiene

| Check | Result |
|---|---|
| `git rev-parse HEAD` == 88f6a065 | ✅ `88f6a065d103e720…` |
| Files changed vs `c89d7d09` | ✅ exactly 3: `ui/session_adapter.py` (+180/−), `ui/session_panel.py` (+1145/−), `tests/test_s3_wire_2_autosave_recovery_ui.py` (+1106) |
| `main_shell.py`, `ivn/*`, `tests/contracts/*` | ✅ none touched |
| Py3.9 AST (`ast.parse(feature_version=(3,9))`) on all 3 files | ✅ clean; no `match` statements; `from __future__ import annotations` present |
| Bare `except:` | ✅ 0 (`except Exception` blocks are all annotated `noqa: BLE001` and log `type(exc).__name__` only; the two `except BaseException:` blocks re-raise after rollback) |

## 2. Test and gate runs

```
PYTHONPATH=… .venv/bin/pytest -o addopts='' -q tests/test_s3_wire_2_autosave_recovery_ui.py \
  tests/test_s3_dod7*.py tests/test_s2_3*.py tests/test_v2_50_opus_p1_clinical_gates.py tests/test_v2_222_doctor_qa_e2e.py
→ 3 failed, 268 passed in 51.02s
```

The 3 failures were there before this WP. I ran the same suite on a clean `git archive c89d7d09` export and got **the same 3 failures** (3 failed, 249 passed, 4 skipped):

| Failing test | Cause | Pre-existing? |
|---|---|---|
| `test_v2_50…::test_p1_2_delete_approved_canal…[doctor-edited_by_clinician]` | `SimpleNamespace` has no `demo_mode`, at `session_adapter.py:378`. This line is unchanged by the WP. | ✅ fails at base too |
| `test_v2_50…::test_p1_3_shell_adapter_failed_install…` | `_FakeShellSession` has no `demo_mode`, at `_restore_draft_pose` (`session_adapter.py:769`). This line is unchanged by the WP. | ✅ fails at base too |
| `test_v2_222…::test_phi_f06_auditor_benign_no_false_positives_and_no_qt_import` | `ImplantVNLib.ui` was left in `sys.modules` by tests run earlier in the session (cross-file pollution) | ✅ fails at base too; **passes in isolation at HEAD (8/8)** |

- All 15 new WP tests pass. `test_s3_dod7_session_autosave.py` and `test_s2_3_dashboard_and_session_roundtrip.py` have no regression.
- `scripts/check_portability.py` → `OK: 0 portability violations found.` (exit 0)
- `scripts/check_windows_readiness.py --strict` → `369 files, 0 findings (strict)` (exit 0)

## 3. Safety review (per audit brief)

**DoD #7 save/reopen/edit: no regression.** `save()` still calls `save_session()` unchanged and only adds bookkeeping afterwards. `open()` keeps the P1-3 rollback on a failed install and now also stops the timer and clears pending recovery. `capture()` was refactored into `_enrich_cad_for_snapshot()`:
- The sinus and guide enrichment still applies only in demo preview.
- `draft_implant_pose` and `multi_implant_drafts` are filled in only when the CAD field is empty.
- The DoD #7 and S2-3 round-trip suites pass.

**CS-2 approval bypass on restore: none found.** `restore_pending_recovery()` enforces these guards:
1. `_assert_editable()` and `_assert_bound()` run first, so patient-consultation read-only mode blocks restore. This is covered by a test.
2. An explicit confirmation dialog is shown. `_qt_confirm_dialog` defaults to **No** and fails closed when Qt or `QMessageBox` is missing.
3. `assert_human_clinician()` runs **before** any live state or the ReviewGraph is touched. An AI actor is blocked; covered by a test.
4. TOCTOU re-read: `read_slot()` is re-verified and the SHA-256, case_key, schema and saved_utc must match the banner.
5. `_reset_cs2_approvals_for_recovery`:
   - It **always** runs `new_version(approved_plan)` when the artifact is approved. This cascades to `report_bundle` (`depends_on=["approved_plan"]`), so `can_export_report()` and `can_enter_patient_mode()` become False.
   - It forces `user_edited=True` and `requires_doctor_confirmation=True`.
   - It drops `patient_consultation` mode to `audit`.
   - It resets the gate on a decoded copy (`_decode_gate(_encode_gate(…))`), not on the live object.
6. `_after_recovery_install` clears `_decision_inputs`, `real_decision_pose` and `_demo_panel_actor`, which forces safety to be re-evaluated live.

**Silent overwrite of live edits: none found.** Restore warns explicitly when there are unsaved live edits, both in the banner and in the confirmation dialog. While recovery is pending, `checkpoint_autosave()` refuses to write, so the crash slot is not rotated by edits. A test asserts this, and I confirmed it independently. One exception, for crash data rather than live state, is listed as **P2-1**.

**SHA-256 tampering, symlinks and corrupt JSON fail closed.** `ivn.session_autosave` verifies the envelope, uses `O_NOFOLLOW`, rejects reparse points and symlinks, and falls back to older slots. The WP tests cover:
- corrupt slot 0 → falls back to slot 1;
- tampering after detection → TOCTOU block;
- a symlinked autosave directory or slot → fails closed;
- missing fields or a SHA mismatch.

An embedded `content_sha256` is also re-verified, and v1 payloads carrying v2-only keys are rejected.

**PHI and host-path leaks: none found.**
- The banner, diff and status show only a UTC timestamp, a short SHA (`8 · cuối 8`), a geometric diff and FDI numbers. They have been checked with `has_explicit_phi_text`.
- Logs record `type(exc).__name__` only.
- The clinic `case_key` used as the autosave directory name is `clinic_(lower|upper)_[0-9a-f]{32}` (a hash), and it passes through `validate_case_key`.
- `save_snapshot()` applies `_validate_payload_zero_phi` to every payload.

## 4. Findings

### P2-1 — Pressing "Lưu phiên" while the recovery banner is pending dismisses the crash snapshot without a discard confirmation
`session_panel.py` `save()` sets `self._pending_recovery = None` and calls `mark_session_saved()`. After that, the next 3 `record_edit()` calls rotate the slots and **evict the crash snapshot**. The clinician never sees the "Bỏ qua bản tự lưu" confirmation, which contradicts the WP's own comment in `checkpoint_autosave` ("Never rotate over or evict an unreviewed crash snapshot before clinician decides").

Independent probe (temporary, now deleted): after a crash, rig B → `panel.save()` → `pending_recovery=None`, **0 dialogs**. Three edits later, the crash SHA is no longer in any slot.

This loses planning work only. It does not bypass the safety gate (CS-2 is unaffected), and the clinician did press Save explicitly → P2.

Suggested fix, any one of:
- disable Save while `_pending_recovery` is set;
- ask "save will discard the crash snapshot";
- keep the pending state and not call `mark_session_saved` until the clinician decides.

### P2-2 — Exceptions outside `(ValueError, OSError, TypeError)` from the autosave payload provider escape `record_edit` / `undo` / `redo`
The new code calls `checkpoint_autosave(force=True)` **after** `self._active().record(...)` has committed the edit, and it catches only `SessionAutosaveError, SessionStateError, OSError, ValueError, TypeError`.

`_build_autosave_payload` can raise other types:
- `validate_clinic_identity` → `ClinicImportError`, a subclass of `RealSampleError` → `DemoCaseError` → **`RuntimeError`**;
- `AttributeError` or `KeyError` from bundle or metadata.

When that happens, `record_edit` raises even though the edit was already committed to the stack, and `_notify_shell()` is skipped. The probe confirmed it: an injected `RuntimeError` propagated out of `record_edit` with the new pose already in the stack. `_build_baseline_payload` has the same gap, which affects `bind_case`, `open` and `save`.

Nothing is silently written to disk (fail-closed), but the UI ends up out of sync. Autosave is an auxiliary feature, so it should never break a primary edit → P2.

Suggested fix: inside `checkpoint_autosave` and `_build_baseline_payload`, add an `except Exception` that sets `_last_autosave_error` and logs `type(exc).__name__`.

### P3-1 — Synchronous fsync on the UI thread for every CAD command
`record_edit`, `undo` and `redo` each write an fsynced snapshot plus rotate the slots synchronously. Drag edits are already debounced, but on Windows with slow disks or antivirus this can cause stutter. Measure in PythonSlicer, or let the 30 s timer handle it (`force=False`).

### P3-2 — `SessionPanel.dispose()` and `mark_clean_shutdown()` are not wired into `main_shell` cleanup
This was out of scope (no edits to `main_shell` were allowed). The timer is parented to the widget, so there is no leak. Without a clean-shutdown sentinel, though, a normal exit with unsaved edits will show the banner on the next open. That behaviour is acceptable, but it should be wired in a later WP.

### P3-3 — A diff that only changes `review_lock` keeps upstream approvals (registration / anatomy_canal / implant_candidates) from the autosave
Only `approved_plan` and its downstream are always reset. Export and patient mode are still blocked, so CS-2 is not bypassed. Even so, the autosave is SHA-256 only (no HMAC), so these approvals carry the same trust level as an `.ivnsess.json` file. A note in the threat model is enough.

### P3-4 — The `confirmed=True` keyword on `restore_pending_recovery` / `discard_pending_recovery` skips the dialog
These are programmatic APIs only; the UI always passes `False`, and restore still requires a human clinician. Consider making the parameter private (`_confirmed`) or documenting it as test-only.

## 5. Conclusion
No P0 or P1. The WP keeps to its 3-file scope, causes no regression in DoD #7 or the P1 clinical gates (the 3 failures exist identically at the base commit), resets CS-2 on recovery, fails closed on integrity problems, and leaks no PHI. **PASS.** I recommend fixing P2-1 and P2-2 before or right after merge, and confirming the banner and timer on real `real_lower`/`real_upper` in PythonSlicer GUI before claiming GUI-level verification.
