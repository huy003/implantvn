**VERDICT: PASS**

**P0 0 / P1 0 / P2 0 / P3 5**, plus one pre-existing environment failure and two open items.

**What was tested:** unit tests, mocks and AST checks on `.venv` (Python 3.13) and on Rosetta PythonSlicer 3.9.10. Nothing ran on `real_lower` or `real_upper`. Live Run #19 waits until both S3-PRE-RENTAL-FIXES and S3-UX-14-DOCTOR-POLISH are merged into `main`. Nothing has been run on Windows or checked clinically.

The worktree is unchanged: HEAD is still `ddd7c223` and `git status` shows only the DONE.md that was already there. I deleted the one dry-run output folder my run created; that path is gitignored.

## Independent runs
| Check | Result |
|---|---|
| `.venv` pytest, all 8 suites | **219 passed, 1 skipped** |
| Rosetta PythonSlicer 3.9.10 pytest, all 8 suites (UTF-8, clean env, `audit_qa_hyg_pt39`) | 218 passed, 1 skipped, **1 failed**: `test_v2_55::test_windows_smoke_bundle_standalone_without_pythonpath_or_site` fails with `python-real -S` → "No module named 'encodings'". This WP doesn't touch that test or its script, and the same test fails the same way on a `git archive` copy of base `30fe1d2a`. It's an environment problem, not a regression. |
| `doctor_qa_e2e.py --dry-run` | `DRY_RUN_OK` |
| `check_portability.py ivn slicer scripts` | 0 violations |
| `check_windows_readiness.py --strict ivn slicer scripts` | 380 files, 0 findings |
| `check_wp_gate.py --wp S3-UX-14-DOCTOR-POLISH --base main` | OK |
| `ast.parse(feature_version=(3,9))` on all 12 files | all OK |

## Lock-by-lock
| Lock | Verdict | Evidence |
|---|---|---|
| Scope | PASS | Exactly the 12 authorised files changed. 0 touches to `ivn/*`, `guide_export_step.py`, `sinus_panel.py`, `tests/contracts/*`. |
| **LOCK 8** | PASS | I compared function bodies by AST against base: `_is_owned_rim_node`, `_custom_rim_ready`, `_insertion_mode_allowed`, `_draw_rim`, `_clear_rim`, `clear_scene` and `_sync` are identical. Only 5 functions changed: `__init__`, `_on_check_sleeve_offset`, `_finish_insertion`, `_finish_preview`, `_render_vendor_drill_readonly`. The rim-button enable block is untouched. |
| LOCK 1 | PASS | `scroll_reveal.py` imports only `typing`. It stops on mock objects and on parent cycles (checked with a probe of my own). It checks guard, then visibility, then activates the layout, then calls `ensureWidgetVisible` (with a 1-argument fallback). `singleShot(0)` is only used when the scroll area is a real `QScrollArea`. All 9 call sites are on success paths; in `multi_implant_panel` none is in a `finally`, and papilla is gated on `papilla_qc_error is None`. |
| LOCK 2 | PASS | Margins are `(0,8,0,18)` and `(0,4,0,10)`. E2E line 1967 uses `getattr(pro,"print_label",None) if not fast`. |
| LOCK 3 | PASS | One string changed, with no `/`. The quoted labels exist in `sinus_panel.py` (lines 1055, 1084, 1104). The `test_v2_200` asserts cover the new hint and that `draft_ai` stays in the tooltip. |
| LOCK 4 | PASS | Reframe happens only for `Conventional`, only when the layout actually changed and `preview_node` is visible. It runs via `singleShot(0)` with a `_disposed` guard and uses `merge_bounds`/`_node_bounds`, a pose box of ±16/±12 mm, `ren.GetSize()` and `occ=0.58`. The diff has 0 calls to `resetFocalPoint`, `setFocalPoint`, `processEvents`, `np.subtract`, `SetBoxVisible` and no `* -1`. |
| LOCK 5 | PASS | The epoch only goes up when repaint, `busy_cb(True)` or `setOverrideCursor` actually succeeded. The cursor is restored in `finally`. Reveal runs after `busy_cb(False)`, so the BLOCKED path is covered too. The E2E hint and `epoch_after > epoch_before` are wired in; `_PROGRESS_HINTS` is unchanged. |
| LOCK 6 | PASS | All 9 roles are covered and match `ivn/catalog.py:1120` exactly. Both the drill panel and `_render_vendor_drill_readonly` use the same table. The column is found by the `"Loại"` header. Unknown roles keep their original code; mapped roles keep the original code in the tooltip. |
| LOCK 7 | PASS (mocked only) | Runs only on `real_lower`; `--fast` records `SKIPPED_FAST`. Points are taken at r ∈ [5,8] mm with \|n·up\| ≥ 0.5, going counter-clockwise; my flat-mesh probe gave 8 points at r ≈ 6.5 mm with positive signed area. `setPlaceModeEnabled(False)` is called before `AddControlPointWorld`. There are three outcomes: ESTIMATED passes; BLOCKED passes only with "Vùng lẹm cần block-out", and that text survives `_format_step7_blocked_status` (Nit #5); "vượt ra ngoài vùng lưới IOS" fails. The clear-rim assert works whether the node is removed or just emptied, and the leftover `_insertion_error` is reset by `refresh` → `_reset_insertion`. |
| LOCK 9 / Nit #4 | Pending | Live Run #19 has not run; it must run on `main` after both merges. |

## P3 findings (none blocks merge)
1. **`scroll_reveal.py` doesn't catch its own errors.**
   - In `_finish_insertion` and `_finish_preview` the reveal call sits inside a broad `except Exception`. If it ever raises (for example a `RuntimeError` from an already-deleted Qt widget), a valid result becomes `_block_insertion` or `_clear_preview`.
   - In the `finally` of `_on_check_sleeve_offset`, an error would hide the real return value or exception.
   - This fails closed, so it isn't clinically unsafe. Suggested fix: catch `RuntimeError`, `AttributeError` and `TypeError` inside the helper.
2. **The custom-rim point picker can return far too many points** (`doctor_qa_e2e.py`, `_select_custom_rim_centroids_lps`). When fewer than 4 of the 8 sectors have candidates, it returns every candidate. My probe on a one-sided mesh got 116 points, which could make a self-crossing curve and slow down the markup. Suggested fix: cap the count or fail loudly.
3. **The 3D view always looks from above** (`studio_chrome.py`, `_reframe_3d_for_guide_preview`). The view direction is fixed at vz = +0.45 (superior) for both arches. On `real_upper` that may look at the guide from the bone side. Check this in Run #19 on `real_upper`.
4. **The step-7 view can visibly jump.** `multi_implant_panel._finish` runs `_publish`, `_publish_papilla` and `_publish_allonx` in one tick, so up to 6 reveal calls fire and the last label wins.
5. **One unrequested change in `doctor_qa_e2e.py`:** `from ImplantVNLib.logic import sinus_step` became `importlib.import_module(...)`. It behaves the same and is within the authorised files, but the spec doesn't mention it.

## Still open
- Nit #6: the Owner or a dentist needs to confirm "Mồi" as the label for `initial`.
- LOCK 9 / Run #19 on `real_lower` and `real_upper` after both merges. This is also where the live custom-rim check and the P3 #3 camera check on `real_upper` happen.