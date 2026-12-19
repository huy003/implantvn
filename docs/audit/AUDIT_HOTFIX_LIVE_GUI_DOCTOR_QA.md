# AUDIT — HOTFIX-LIVE-GUI-DOCTOR-QA (Step 5, cross-ecosystem)

- **Auditor:** Claude Opus 5.5 High · max5x (independent; not the author)
- **Audited SHA:** `4fdf15bb0b2100b0e49173b1560ed9a75f55cd8c` (detached HEAD, off `main @ b8251d65`)
- **Date:** 2026-12-19
- **Verification level:** static read + targeted pytest (fake_qt / mocks) + independent probes. **No PythonSlicer real-case run in this audit** (the brief excluded slow `real_lower`/`real_upper` runs). This is not a live-GUI or clinical acceptance.

## VERDICT: **PASS** — P0: 0 | P1: 0 | P2: 0 | P3: 3 (+1 pre-existing, not caused by this change)

## 1. SHA, scope, hygiene — PASS
- `git rev-parse HEAD` = `4fdf15bb…` ✔; 3 commits `f8daafcf`, `f187306b`, `4fdf15bb` on top of `b8251d65`.
- `git diff --stat b8251d65 HEAD` shows **exactly 7 files**, all expected: `scripts/doctor_qa_e2e.py`, `chairside_panel.py`, `guide_export_panel.py`, `main_shell.py`, `multi_implant_panel.py`, `prosthetic_panel.py`, `tests/test_hotfix_live_gui_doctor_qa.py` (new, 848 lines). Totals: +1083/−43.
- No edits to `tests/contracts/*` or to existing `test_v2_*` files. Working tree is clean.
- All 7 files parse with `ast.parse(feature_version=(3, 9))` ✔. The diff adds **no** `except` clauses to source (0 bare `except:` and 0 new `except Exception`).

## 2. Clinical safety & governance invariants — PASS
- The diff does not touch `ReviewGraph`, approval transitions, the CS-2 export blocks, `report_guard`, PHI/F06 auditor logic, flush-shoulder gates, or the Demo/Audit mode predicates.
- `open_drill_protocol()` still runs every earlier guard unchanged: `_loading`/`_closing`, no case, `layers.mode == "clinician"`, `is_intake_blocked is not False`, and `can_drill = guide._drill_available()`. The new force-expand of `drill_box` in Full (advanced) mode runs only after `can_drill` is true and `current_step == 7`. That is the same predicate as `can_simulate` in `GuideExportPanel.refresh()` (`guide_export_panel.py:2356`), so re-expanding after `refresh()` cannot override a refresh that collapsed the box for safety. `_refresh_drill` still runs its own `approval_required` / `_clinician_allowed` / vendor-sequence checks.
- In `multi_implant_panel.py`, the empty-dict All-on-X result no longer reaches `_apply_allonx_to_report`. That function already returned early on an empty dict (`:1108`), and `_cancel_allonx` had already reset `allonx_qc_bundles` at submit, so behaviour is the same. The worker-exception path now shows `UNKNOWN (chưa tính được)` instead of leaving the label stale. This fails closed and is an improvement.
- `_on_select_step` no longer puts the raw missing note in the status bar. The note is still shown in full, sanitized, in the per-step `_missing_labels` (`main_shell.py:1853-1860`), so the pointer "xem chi tiết bên dưới" is accurate.
- `doctor_qa_e2e.py`: only how Qt values are read changed. The pass/fail criteria for the QC, PHI and export checks are not loosened.

## 3. Live-GUI & PythonQt safety — PASS
- **`_qt_attr_value` / `_qt_int`:** independent probe confirms an int property returns 5, a zero-arg/optional-arg method (`rowCount(parent=None)`) returns 3, a missing attribute returns the default 0, and a bool property (`visible`) returns True. This fixes the live `dp.table.rowCount()` crash (a PythonQt `int` property). It is also applied to `_tabs.count` / `currentIndex`, `cancel_btn.visible` and label `.text`. The `GetDisplayNode()` guard checks for `None` and callability before `GetVisibility()`.
- **`_has_progress_indicator()`:** now also reads `multi_panel.status`, `papilla_label` and `allonx_label`. Each read is guarded by `getattr(..., None)`. `"Đang tính"` is already in `_PROGRESS_HINTS`.
- **`chairside_panel.py`:**
  - Basic 4-step mode still sets `_quick_box = drill_box`, so `_close_quick()` still collapses it.
  - Full 9-step mode never assigns the drill box to `_quick_box`, and clears it if it was stale. So `_close_quick` can no longer collapse the drill box in Full mode.
  - The scroll-area walk is bounded to 64 steps and falls back to `self.scroll`. `reveal()` now also checks `guide._disposed`.
- **`guide_export_panel.py`:** `WrapAllRows` and `noneDisplay` are both guarded with `callable`/`hasattr` and are safe under fake_qt. `form.addRow(draw)` is valid as a single-widget overload. The six-decimal spinboxes are now stacked in rows; `direction_spins` is still a 3-tuple. `&&` escaping is applied only to the button and collapsible titles (mnemonic-rendering widgets), not to QLabel tooltips or status text. No code or tests look widgets up by the old `&` text.
- **`multi_implant_panel.py`:** the busy label `"Đang tính..."` is set only after a successful submit and is cleaned up on every exit path:
  - cancel: `prev = None`, label set to `""`
  - stale generation or cancel event: `_clear_busy_label_only`
  - worker returned None or empty: restore the previous text
  - error: `UNKNOWN`
  - success: badge text

  `_quiet_markups_display` applies only to `{"axis", "samples"}`, and every display-node setter is guarded with `hasattr`/`callable`. Display-node setters do not fire the `Point*`/`Mesh`/`Transform` events that `_watch` observes, so they cause no invalidation loop.
- **`main_shell.py`:**
  - `_sanitize_catalog_path_note` probe: `"cần nạp file config/…json"` becomes `"…file cấu hình catalog hãng tại máy"` with no `file file`. The `File`, plain-path and "Thiếu catalog…" variants are also clean.
  - `_flush_ui_events` checks for `None` and callability of `repaint` and `QApplication.processEvents`. It runs inside `try` with `_loading = True`, and the `_closing` early return still goes through `finally` to reset `_loading`.
  - The status text keeps the prefix `"Đang mở Bước {n}."`.
- **`prosthetic_panel.py`:** the title is now `"Phục hình · NHÁP nghiên cứu"` and keeps the NHÁP/research label. The pipeline text "Margin → đáy mão → mão trên Ti-base + kênh vít" moves to a word-wrapped subtitle QLabel, so no content is lost.

## 4. Independent tests (`-o addopts=""`, serial, UTF-8, repo `.venv`, `ivn` resolves to this worktree)
| Suite | Result |
|---|---|
| `tests/test_v2_222_doctor_qa_e2e.py` (standalone) | **8 passed** |
| `test_hotfix_live_gui_doctor_qa.py` + `test_v2_40_panel_regressions.py` + `test_v2_43*` + `test_s2_3_dashboard_and_session_roundtrip.py` | **78 passed** |
| Wider sweep: 22 test files that reference the changed symbols (chairside/multi/guide/prosthetic/main_shell) | 616 passed, 18 skipped, **5 failed — all pre-existing** (see PRE-1) |
| `scripts/check_portability.py` | `OK: 0 portability violations` |
| `scripts/check_windows_readiness.py --strict` | `347 files, 0 findings (strict)` |

## 5. Findings
- **P3-1 — `multi_implant_panel.py:391-405`:** `_quiet_markups_display` permanently changes the display node of the fiducial nodes the user selects for `axis`/`samples`. It sets `TextScale` to 0 and hides labels, and never restores them. If the same markups node is reused in another panel or step, its labels stay hidden there too. This is a UX side effect only; positions and computations are unaffected.
- **P3-2 — `chairside_panel.py:1041-1051`:** the cycle guard uses `id(node)`, but PythonQt can return a new wrapper for the same C++ widget, which makes the guard ineffective. The 64-step bound still guarantees the loop ends, so this is harmless.
- **P3-3 — `main_shell.py:1419-1425,1438`:** `QApplication.processEvents()` during a case load lets other queued UI events run while `_loading` is true. The load, `go` and `_on_select_step` paths check `_loading`/`_closing`, but any handler that does not check `_loading` could run mid-load. This is a re-entrancy risk to keep in mind; no concrete failure was found.
- **PRE-1 (pre-existing, not counted):** 5 tests fail identically at baseline `b8251d65` (re-run from `git archive` in a temporary directory: same 5 failed, 180 passed):
  - `test_v2_50_opus_p1_clinical_gates.py::test_p1_2_…[doctor-edited_by_clinician]` and `::test_p1_3_…`
  - `test_v2_68_slicer_panel_p2_cleanup.py::test_v239_p2_1_…` (3 tests)

  The cause is `AttributeError: … has no attribute 'demo_mode'` at `session_adapter.py:347/603`. That file is not touched by this hotfix. This needs a separate ticket for the Lead.

## 6. Summary
The hotfix is tightly scoped (7 files). It fixes the live PythonQt `rowCount` crash with a helper that works for both properties and getters, plus all 5 Vision-QA UI defects. It does not weaken any governance or safety gate; the All-on-X error path is fail-closed and slightly stricter than before. The targeted suites pass, and the portability and Windows checks report 0 findings. **PASS (P0 0 | P1 0 | P2 0 | P3 3).**

**Still open before merge:** the CLAUDE.md requirement of a `REAL_CASES` PythonSlicer run on `real_lower`/`real_upper` for UI work was not re-run in this audit. The Lead should confirm that evidence exists before merging into `main`.
