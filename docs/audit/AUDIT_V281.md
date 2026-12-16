# AUDIT-V281 — Independent adversarial audit of `V2-81` (`e4402f5`) · Claude Sonnet 5.5 High
VERDICT: PASS (0 P0 · 0 P1 · 1 P2 · 3 P3)

## Scope & integration
- `git diff 4d68d63..HEAD --stat`: exactly 5 files (`ivn/catalog.py`, `ivn/real_setup.py`, `scripts/check_l6_data_readiness.py`, `tests/test_v2_81_*.py`, `V2-81_DONE.md`). 0 edits in `tests/contracts/`, `slicer/`, `sinus.py`, `bridge.py`, `multi_implant.py`, `guide_window.py`, `print_model.py`. `team/V2-80/82/83` have 0 diff vs `4d68d63`, so there is no overlap.
- `ivn.__file__` resolves inside `AUDIT-V281` (`.venv` 3.14.6). 0 `CephVN` strings in code or tests (only the gate label `ZERO_CEPHVN_OK` in the DONE note; P3-4).

## Attacks (scratch scripts, not committed; all through `resource_guard`)
- **Template (`BSP-M5-01`):** `generate_commercial_catalog_template` and `real_setup.write_templates` contain 0 brand names and 0 numeric specs (only `step_index`). `validate_commercial_catalog_bundle` returns `PLACEHOLDER_ONLY`/`INVALID_DATA` with `clinic_unlock_allowed=false`. `setup.validate_catalog` raises `SetupError` on both templates. Re-generating without `overwrite=True` is refused.
- **Validator, about 75 mutations, 0 accepted** (except the P3-2 note): dup JSON key, dup `ref`/`id`/alias/case/whitespace, `NaN`/`±Inf`/`1e999`/`10**400`, `bool`, `np.bool_`/`np.float64` (direct), `inner>=outer`, negative or zero dimensions, non-increasing drill diameters, working length too short or not in the kit list, flags `"false"`/`0`, unicode and zero-width placeholders, depth-5000 JSON, binary file, directory as path.
- **±1 ULP:** sleeve wall `5.8` is accepted, `nextafter(5.8,0)` is `SLEEVE_WALL_TOO_THIN`, and inner `+1ULP` is rejected. The drill-stop wall behaves the same (exact `Fraction` of the decimal repr).
- **PHI zero-echo:** 17 payloads × 17 fields = 289 combinations (VN phone, CCCD, email, patient name, `/Users/alice`, `C:\Users\alice`, UNC, `file://`, `~/`) plus PHI keys, numeric ids, duplicate-key names, and a PHI-named directory. All were rejected by both validators. No sentinel appeared in any report or `SetupError` message. No absolute paths were echoed.
- **`AUDIT-V216 P2-1` rollback:** 48 scenarios (both-existing, #1-new, #2-new, both-new × `PermissionError`/`ENOSPC`/`EIO`/`KeyboardInterrupt` × fail at stage #2/replace #2/replace #1) with modes `0640`/`0444`. All preserved bytes and modes, deleted newly created files, left 0 `.tmp`/`.bak` leftovers, and re-raised the original exception.
- **L6 harness:** under `env -i`, both `.venv` 3.14.6 and `PythonSlicer` 3.9.10 report `27/35 L6`, `0 L7`, 4× `MISSING_DATA`, exit `0`. `--strict` exits `2`. The synthetic sinus baseline gives `READY_FOR_L6` (`CLINICIAN_CONFIRMED`) on both interpreters. 58 Group-B mutations: FOV-truncated, no manual RBH, 28 non-human or malformed `rbh_confirmed_by` values (ai/gemini/claude/gpt/codex/fullwidth/zero-width/padded/non-str), bad `manual_rbh_mm`, path traversal. All failed closed. 0 PHI/path echo in stdout/stderr, JSON and text modes, with PHI-named input dirs (4 groups).

## Static / tests
- pytest (`-q -n 1`): `test_v2_81*`, `v2_16*`, `audit_v216*`, `v2_59*`, `v2_63*` → **500 passed**. `AST_39_OK 4 3.9.10`, `check_portability` 0 violations, `check_windows_readiness` 267 files 0 findings, `check_wp_gate --wp V2-81 --base main` OK.

## Findings
- **P2-1** Harness `evaluate_group_b_sinus` uses `manifest.get("error_budget_mm", 0.5)` (a silent hardcoded default) and has no upper bound. `error_budget_mm=1e9` returns `READY_FOR_L6` (reproduced), although `rbh_after_budget` would be hugely negative. Fix: require the budget in the manifest, bound it, and fail if `rbh_after_budget_mm <= 0`. Non-blocking because the harness is research-only and the library takes the budget from the caller.
- **P3-2** Split mode (`--catalog` + `--kit`) ignores a junk catalog-embedded `drill_kit` (`{"x":1}`) and reports `valid`; `install()` requires an embedded kit. Merge or reject it explicitly.
- **P3-3** argparse "unrecognized arguments" echoes the user's own argv (a PHI-named path) to stderr.
- **P3-4** `V2-81_DONE.md` contains the literal `CEPHVN` gate label, so the "0 CephVN" grep is not literally 0.
