# AUDIT — S3-WIRE-6-STACKABLE-GUIDE-FIT-UI

- **Auditor:** Claude Opus 5.5 (max5x), independent Step 5 cross-ecosystem audit, read-only on source/tests
- **Audited SHA:** `ada35e0818a339d92287d203e95fd03a44eb5c71` (HEAD verified)
- **Base:** `c89d7d09` (S3-DOD5 merge)
- **Date:** 2026-12-19
- **Verification level:** host pytest with Qt stubs/mocks + an independent headless probe. **No** run under `PythonSlicer` on `real_lower`/`real_upper`, **no** Windows run, **no** clinical acceptance.

## VERDICT: **PASS** — P0 = 0 · P1 = 0 · P2 = 2 · P3 = 2

---

## 1. Scope and hygiene

| Check | Result |
|---|---|
| `git rev-parse HEAD` == `ada35e08…` | ✅ `ada35e0818a339d92287d203e95fd03a44eb5c71` |
| Files changed vs `c89d7d09` | ✅ Exactly 2: `slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py` (+1969/−22) and `tests/test_s3_wire_6_stackable_guide_fit_ui.py` (+1255 new) |
| `main_shell.py`, `guide_export_panel.py`, `ivn/*`, `tests/contracts/*` | ✅ Not touched |
| Working tree | ✅ Clean at start |
| Py3.9 AST (`ast.parse(feature_version=(3,9))`) | ✅ Both files parse; no `match` statements |
| Bare `except:` | ✅ 0 in both files |
| New `except Exception` | ✅ 0 added. All 6 `except Exception` blocks were already in the base file. |
| Import resolution in the test run | ✅ `ivn.stackable_guide_cad` and `guide_window_panel` resolve to the worktree, not another checkout. The external `PYTHONPATH` entries `/Users/…/implant/{ivn,slicer}` do not exist, so they have no effect. |

## 2. Commands run

| Command | Result |
|---|---|
| `pytest -o addopts='' -q tests/test_s3_wire_6_stackable_guide_fit_ui.py tests/test_s3_dod5*.py tests/test_s3_dod12*.py` (serial, no `-n`) | ✅ **125 passed in 35.05 s**, exit 0 |
| `python scripts/check_portability.py` | ✅ `OK: 0 portability violations found.` exit 0 |
| `python scripts/check_windows_readiness.py --strict` | ✅ `369 files, 0 findings (strict)` exit 0 |
| Independent probe `/tmp/audit_wire6/probe/p.py` (headless, `_HAS_QT=False`) | Confirms finding P2-1 below |

## 3. Safety posture review (guide_window_panel.py)

### 3.1 Stackable guide CAD (DoD #5): draft-only ✅
- **No silent fake coordinates for the osteotomy Z.** The reduction-Z spin starts at the sentinel `_REDUCTION_Z_UNSET = -501.0`, labelled "Chưa nhập". Any value ≤ `-500.5` is read as unset (`_read_stackable_config`). With Tier 2 on, unset Z, and no `reduction_plane_origin_lps`/`reduction_plane_z` in the context, the panel raises `StackableGuideCADError("… Hệ thống không tự dùng tọa độ mặc định")` (`on_design_stackable_guide`). A `bool` or non-finite context Z is rejected. Test line 1046 covers this.
- **No made-up patient geometry.** If the context is missing, or any of `arch_centerline_lps`, `buccal_normals_lps`, `occlusal_normal_lps` or `planned_implants` is missing, the action is refused with "không tự bịa dữ liệu bệnh nhân". The draft state is cleared on every error path.
- **Export is forced to draft.** The payload is always overwritten with `approved=False`, `draft_ai=True`, `clinician_approval_required=True`, `requires_doctor_confirmation=True` and `not_for_clinical_use=True`. `preset_source="bsr_observed"` is always set on the config. A FAIL assembly can still be saved only as a reference draft, with the banner "KHÔNG ĐẠT QC — KHÔNG DÙNG SẢN XUẤT".
- **Confirmation goes stale correctly.** The confirm checkbox is required to export. Every parameter change and every successful re-design unchecks it (with signals blocked). Without Qt, `_qt_checked(None)` is False, so a headless export is refused.
- **JSON write is guarded.** `_write_json_atomic`:
  - requires the `.json` suffix;
  - rejects control characters, and backslashes on POSIX;
  - checks the whole ancestor and parent chain for symlinks or reparse points, before staging and again just before the replace;
  - requires a regular-file target and an existing parent directory;
  - runs `validate_clean_nested_payload` (PHI/F06);
  - uses `allow_nan=False`, fsync on a temp file in the same directory, then `atomic_replace_with_retry`.

  The returned metadata contains only the file name, with no full path.
- **AI actor blocked.** `is_ai_actor(self._actor(guide))` blocks AI or unidentified actors whenever a guide session exists.

### 3.2 Fit calibrator (DoD #12): no made-up measurements ✅
- **All caliper, resin and layer inputs start empty.** `on_compute_calibration_profile` requires the printer name, resin name, layer height, X/Y/Z and best tooth gap. It also requires either a best-fit bore index or a measured bore diameter. Otherwise it refuses with "Hệ thống không tự bịa kết quả lab".
- **Strict decimal parsing.** `_parse_decimal_text` rejects: mixing `,` and `.`, more than one `,`, `_`, non-ASCII text, `nan`/`inf`/`true`/`false`, and non-finite values. `-0.0` is normalised.
- **No stale save.** Any change to a measurement, the bore choice or a nominal value sets `_lab_inputs_dirty` and drops the draft. `on_save_calibration_profile` then refuses to re-save the old profile until the profile is recomputed.
- **No automatic promotion.** Profiles are always `approved=False` / `draft_lab`. The loader in `ivn/guide_fit_calibrator.py:1674` rejects `approved=True`, and the tests also cover `review_mode` promotion, duplicate keys, corrupt JSON, symlink, dangling symlink, symlinked parent and PHI (tests around lines 1208–1240). `active_calibration_profile()` has **no consumer** outside the panel, so a profile cannot quietly feed manufacturing parameters.
- **Multiple resin lots.** Profiles are keyed `profile_id::resin_lot_id`. An ambiguous `profile_id` that matches more than one lot is refused.

### 3.3 PythonQt safety and layout ✅
- **Property and method access.** Helpers `_qt_call_or_prop`, `_qt_combo_data`, `_qt_combo_index`, `_qt_value` and `_qt_checked` replace direct `.currentData`, `.currentIndex`, `.value` and `.checked` access. This also covers the 7 legacy call sites in the file.
- **Signal hygiene.** Signals connect through `_qt_connect_signal` with a registry, and `dispose()` calls `_qt_disconnect_all`.
- **Text safety.** Labels use `PlainText`, and every UI string goes through `_sanitize_ui_status_text`.
- **Layout.** Both new sections use `ctkCollapsibleButton`, or a toggle `QGroupBox` fallback, with `collapsed=True`. Forms use `WrapAllRows`, combos are compact, and margins are 6/4, which is safe at 374 px. Test line 669–670 asserts `collapsed is True` for both sections.

## 4. Findings

### P2-1: The stackable export governance gate lets export through when session attributes are missing
`guide_window_panel.py:2021-2042` (`_stackable_export_block_reason`) blocks only on these conditions:
- `layers is not None and mode != "clinician"`;
- `gate is not None and is_intake_blocked is True`.

It returns `None` (allow) in all of these cases:
- `session is None`;
- the session has no `layers` or no `gate`;
- `is_intake_blocked` is missing or `None`.

The probe confirmed this: all four of those cases returned `None` for a human actor.

The sibling gate in the same file, `_approval_block_reason` (around lines 1530–1545), fails closed instead. It blocks when `session is None` and uses `is_intake_blocked is not False`.

**Impact is limited.** The output is a draft JSON hard-stamped `approved=False` / `not_for_clinical_use=True`, the confirm checkbox is still required, and AI actors are still blocked. A real `main_shell` session always has `layers` and `gate`. Still, an export gate should fail closed, consistent with the sibling gate.

**Fix:** mirror `_approval_block_reason`:
- `session is None` → block;
- `getattr(layers, "mode", None) != "clinician"` → block;
- `getattr(gate, "is_intake_blocked", None) is not False` → block.

### P2-2: The stackable section cannot be reached in the real Slicer runtime, and there is no evidence on a real case
`_resolve_stackable_context` (line 2101) gets data only from an explicit argument or from `stackable_context_provider`. Nothing in the repo outside the test file supplies that provider: `main_shell.py` was correctly left untouched, per the WP's 2-file scope. In the real app, every stackable action therefore stops at "Thiếu dữ liệu cung hàm…". This fails closed, so it is safe, but the algorithm is not yet connected to the main pipeline.

All verification used Qt stubs and synthetic zero-PHI full-arch fixtures. There was no `PythonSlicer` run on `real_lower`/`real_upper`. CLAUDE.md's merge rules list "UI/Slicer/CAD WP that only runs a Qt mock / avoids real_lower/real_upper" as a rejection condition, and the Owner's parity rule forbids leaving L3 algorithms isolated.

**Lead must open a follow-up WP** that:
- builds the stackable context (arch centerline, buccal and occlusal normals, planned implants, hazards, bone mesh) from the live `GuideExportPanel` session in `main_shell`;
- runs it under `PythonSlicer` (UTF-8) on `real_lower`/`real_upper`.

This finding does not block the audit. Mandating that follow-up is the Lead's decision.

### P3-1: `assert` is used for type narrowing in the calibrator compute path
At `guide_window_panel.py:2588-2589`, the asserts are stripped under `python -O`. This is harmless: each value has already been enforced non-`None` by `_parse_decimal_text(required=True)`. Prefer `typing.cast` or an explicit `if … raise`.

### P3-2: Path and symlink guard helpers are copied into the UI module
`_is_os_root_symlink`, `_is_symlink_or_reparse_point`, `_has_symlink_or_reparse_in_chain` and `_write_json_atomic` (lines 433–540) copy logic that already exists in `ivn/guide_fit_calibrator.py:296-398`. That includes the darwin `/var`, `/tmp`, `/etc` root-symlink exemption. Two copies risk security drift. A later WP should move them into a shared `ivn` helper; this WP could not, because `ivn/*` was out of scope.

## 5. Residual / not verified
- Not checked: `PythonSlicer` on `real_lower`/`real_upper`, actual Slicer CTK rendering at 374 px, Windows execution, and clinical acceptance.
- `python scripts/check_wp_gate.py --wp S3-WIRE-6…` was not part of this audit brief and was not run.
