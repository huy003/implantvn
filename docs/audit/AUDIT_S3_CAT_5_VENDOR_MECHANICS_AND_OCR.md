**VERDICT: `PASS` — P0 0 / P1 0 / P2 1 / P3 4. One condition: merge S3-CAT-5 together with, or immediately followed by, the S3-UX-13 main_shell bridge (see P2-1).**

# AUDIT — S3-CAT-5 Vendor Mechanics & Vision OCR (`team/S3-CAT-5-REAL-VENDOR-MECHANICS-AND-OCR @ d5491da5`, base `main @ a9ec9d55`)

Auditor: Claude Opus 5.5 High, an independent session that did not write this code. Date: 2026-12-20. No tracked files were modified. All `/tmp` probe, base and combo trees were deleted afterwards. The worktree is clean apart from the worker's untracked `outputs/agent_mailbox/to_claude/S3-CAT-5_DONE.md`, which was already there.

## Verification tier
- What ran: synthetic and fictional vendor fixtures, `.venv` Python, Rosetta `PythonSlicer 3.9.10` running pytest, static gates, and adversarial probes.
- Not done: no clinical validation, no real vendor catalog approved, no real vendor PDF OCR'd by this auditor, no Windows run (static readiness check only).
- `real_lower`/`real_upper` were not re-run by the auditor. This WP changes catalog, protocol and OCR tooling, not UI, CAD or mesh. The worker's `REAL_CASES` claim was not independently reproduced.
- All outputs stay `ESTIMATED` and require doctor confirmation. `ReviewGraph` was not touched.

## 1. Scope and diff purity — PASS
`git diff a9ec9d55..d5491da5 --name-only` touches exactly the 11 authorized files. There are no changes to `tests/contracts/*`, `main_shell.py` or `drill_protocol_panel.py`.

## 2. Lock verification (#8, #9, #11–#14, R-CAT-1..3, NIT-1) — all PASS

**`guidance_type`**
- Closed set `ALLOWED_GUIDANCE_TYPES = ("c_stop","sleeve_in_sleeve","integrated_collar")`, default `"c_stop"`.
- Allowed only at `$.drill_kit` (catalog) or `$` (kit file). `_scan_nested_units` gives `INVALID_GUIDANCE_TYPE` anywhere else; the matrix rejects it on bundle, sleeve, protocol and step.
- A non-`c_stop` kit that also has `drill_stop` gives `CONFLICTING_GUIDANCE_FIELDS` in the catalog validator, the runtime `_guidance_error`, the matrix, and `_verify_real_catalog_match`.

**`sleeve_in_sleeve`**
- Strict `Fraction` comparisons `0 < key_id < key_od < sleeve.ID`. Codes: `INVALID_KEY_GEOMETRY`, `KEY_EXCEEDS_SLEEVE_ID`, and `DRILL_EXCEEDS_KEY_ID` when `step.diameter >= key_id`.
- `key_height_mm > 0` is required (`INVALID_KEY_HEIGHT`) and is included in the depth stack: `exact_total = L + offset + H + lip_h + key_h + eff_tip`.
- Reach check is strict: `_dec_frac(length) <= exact_total` is rejected, so a flush zero-height collar is still refused (NIT-1). `collar = WL − exact_total`.

**`integrated_collar`**
- `stopper_diameter_mm <= sleeve.ID` gives `STOPPER_CANNOT_SEAT_ON_SLEEVE`.
- `step.diameter >= sleeve.ID` gives `DRILL_EXCEEDS_SLEEVE_BORE` in both runtime and matrix.

**`drill_stop is None` guards (NIT-1, #8)**
- `_require_c_stop()` is used by `build_drill_stop_mesh`, `drill_stop_pocket`, `check_drill_stop` and `measure_window_stl`.
- `build_drilling_sequence` calls `_check_stop` before the line that reads `kit.drill_stop.inner_diameter_mm`.
- The probe confirmed `GuideError` and no `AttributeError` for all 3 modes, including `sequence=None`.

**Per-step tip (R-CAT-2, #9, Lead matrix ruling)**
- `_tip_error` enforces `[0.05, 10]` using `Fraction`, rejects bool, and gives `DRILL_STEP_TIP_EXCEEDS_KIT_ENVELOPE` when `eff_tip > kit_tip`. It is applied in the catalog validator, `build_drilling_sequence`, `real_setup._check_kit`/`check_pair`, and the importer.
- The matrix keeps legacy geometry-only dicts (DOD8 78/78 green). It requires an explicit kit tip as soon as any step declares `tip_length_mm`.
- New dataclass fields are appended at the end with defaults.
- The QC step uses the per-step tip, and the key ID as the bore for `sleeve_in_sleeve`.
- `report_data` uses `max(tip_depth_mm)`, and its `MISSING_KIT` rule applies only to `c_stop`.

**Audited 2-step protocols (#13)**
- `type(...) is bool` gives `INVALID_ALLOW_TWO_STEP_PROTOCOL`.
- The rationale must be 10–500 characters after stripping, with no forbidden unicode, PHI, F06 or placeholder markers; otherwise `MISSING_TWO_STEP_RATIONALE`.
- Fewer than 2 steps gives `INVALID_DRILL_PROTOCOL`. Exactly 2 steps requires the role order initial/pilot → final.
- The audit lives on each protocol in structured mode, never on a step.
- The report shows both the flag and the rationale.

**`real_plan.build_verified_drilling_sequence_for_session_impl` (#14)**
- `ivn.catalog`, `ivn.real_setup` and `.real_unlock` are imported inside the function at call time.
- The `expected_sha256` check and `raw_bytes_before == raw_bytes_after` are both present.
- Any exception fails closed to `None`.

**OCR (R-CAT-3)**
- Runs only with `--ocr` or `--backend vision-ocr`, never in `auto`.
- Lives in a separate `_extract_with_vision_ocr_swift`; `_extract_with_pdfkit_swift` is byte-identical to before.
- Uses `shutil.which("swift")`, an argv list, `shell=False`, `timeout=300`, `PYTHONUTF8=1`, and `_write_verified_temp_pdf`.
- DPI 72–400 (default 200), at most 50 pages (`OCR_PAGE_LIMIT`). The Swift script checks ≤6000 px per side and ≤36 MP before creating `CGContext` (`OCR_PAGE_TOO_LARGE`).
- Errors are coded with no stderr echo. `ocr_pages` appears only on OCR runs.

## 3. Independent evidence

| Run | Result |
|---|---|
| `.venv` pytest (`-o addopts=""`, `PYTHONPATH`=worktree): CAT-5, DOD8 matrix, CAT-4 PDF, CAT-3 T24, CAT-1, import_vendor_catalog, V2-81, V2-193, `tests/contracts/test_de0*.py` | **581 passed, 0 failed** (94 s) |
| Rosetta `PythonSlicer 3.9.10 x86_64`, UTF-8, CommandLineTools `PATH`, py39 pytest on `PYTHONPATH`: AST parse of the 11 files | **11/11** |
| Same: pytest CAT-5 + CAT-4 PDF + V2-193 | **132 passed, 0 skipped** |
| `check_portability.py` | 0 violations |
| `check_windows_readiness.py --strict` | 373 files, 0 findings |
| `check_wp_gate.py --wp S3-CAT-5 --base main` | **OK** |
| Auditor's adversarial probes (42) | **42/42 PASS** |
| Optional wider sweep (108 catalog/drill/report/guide test files) | Incomplete, stopped at ~37% (see note below) |

**Probe coverage (each in catalog validator, runtime and matrix where applicable):**
- `key_od = 5.0 ± 1e-6` against sleeve ID 5.0: −1e-6 accepted; equal and +1e-6 rejected with `KEY_EXCEEDS_SLEEVE_ID`, in both flat and structured form.
- `key_id == key_od` gives `INVALID_KEY_GEOMETRY`. A drill equal to `key_id` gives `DRILL_EXCEEDS_KEY_ID`. `key_height` of 0 or None gives `INVALID_KEY_HEIGHT`.
- `working_length == exact_total ± 1e-6` (raising `key_height` to 1.5 makes the shoulder flush): −1e-6 accepted with a collar of about 1e-6; equal and +1e-6 rejected in both the runtime and the catalog validator.
- Step tip of `0.7 + 1e-6` against kit tip 0.7 gives `DRILL_STEP_TIP_EXCEEDS_KIT_ENVELOPE` in all three. Kit tip `0.05 − 1e-6` and `10 + 1e-6` give `INVALID_DRILL_TIP_LENGTH`.
- `drill_stop=None` in every mode: the mesh, pocket, check and STL functions (plus the `sequence=None` case) all raise `GuideError`, never `AttributeError`.
- Integrated collar: stopper equal to sleeve ID is rejected; `+1e-6` is accepted; a drill equal to the bore is rejected.
- `allow_two_step_protocol` set to `1`, `0`, `"true"` or `None` is rejected in runtime, catalog and matrix.
- Rationale length 9 or 501 is rejected; 10 (after stripping) and 500 are accepted. Tab and bidi characters are rejected.
- A 1-step protocol gives `INVALID_DRILL_PROTOCOL`. A 2-step protocol without permission gives `SHORT_DRILL_PROTOCOL`.
- TOCTOU: rewriting the catalog bytes between the two reads returns `None`. A forged `expected_sha256` returns `None`.
- `report_data` does not return `MISSING_KIT` for non-`c_stop` kits. QC target depths are `[10.3, 10.7]`.

**Partial sweep note:** before the run was stopped (~37%), it showed 2 failures (`F` at about 7% and 17%) that I did not identify. The worker reports 2 failures that already exist at `a9ec9d55`: CAT-4:974 and V2-65:996. That count matches, but I have not confirmed the attribution. The Lead should run those two node IDs on both `a9ec9d55` and `d5491da5` before merging.

## 4. Findings

### P2-1 — The live UI path stops loading importer-built catalogs until the S3-UX-13 bridge lands (fails closed, merge-ordering condition)
- **What changed:** `_verify_real_catalog_match` (in `real_plan.py`) now compares each step's `tip_length_mm` in the catalog with `kit.drills[i].tip_length_mm`.
- **Why it breaks:** the live entry point `main_shell.build_verified_drilling_sequence_for_session`, which `studio_chrome` and `main_shell:823` call, is unchanged because it is out of scope. It still builds `DrillSpec` without `tip_length_mm`, and it still rejects 2-step and non-`c_stop` kits. The new `_impl` is not called from any live path yet.
- **Reproduced:** take a `READY_FOR_L6` 3-step `c_stop` catalog where each step's `tip_length_mm` equals the kit tip. That is the shape `import_vendor_catalog.py` produces when its `tip_length_mm_optional` CSV column is filled.
  - At `a9ec9d55` the live path returns a verified sequence.
  - At `d5491da5` it returns `None`, which the UI shows as `MISSING_KIT`.
  - The new `sleeve_in_sleeve`, `integrated_collar` and 2-step catalogs also return `None` on the live path.
- **Safety:** no unsafe output; it fails closed.
- **Verified fix:** with `main_shell.py` from `team/S3-UX-13-BSR-3D-CURVE-AND-WINDOW-UX @ b0861794`, which delegates to `_impl`, on top of HEAD, the live path returns a sequence for all 3 modes and for the equal-tip catalog. On that same combined tree, CAT-4 export-gate wiring + CAT-5 = 97 passed.
- **Condition:** do not leave `main` between the CAT-5 merge and the UX-13 merge. Merge them together or back to back, and rerun `test_s3_cat_4_export_gate_wiring` + CAT-5 on the merged result.

### P3-1 — OCR blocks the whole document if any OCR'd text looks like a host path
`extract_pdf_pages` raises `OUTPUT_PATH_LEAK_BLOCKED` when OCR'd page text matches `_HOST_PATH_RE`. The non-OCR backends only scan metadata. A vendor manual that prints something like an install path (`C:\…` or `/opt/…`) would fail OCR entirely. Also, in subset mode `page_count` counts the pages extracted, not the pages in the document.

### P3-2 — Importer naming and audit scope
- The importer still uses the code `DRILL_TIP_LENGTH_MISMATCH`, but it now means "exceeds the kit envelope". The catalog validator uses `DRILL_STEP_TIP_EXCEEDS_KIT_ENVELOPE` for the same thing.
- The importer copies a single kit-level `allow_two_step_protocol` and rationale onto every generated protocol, so one rationale authorizes 2 steps for all of them.

### P3-3 — `--ocr-pages` is silently ignored without `--ocr`
This is intentional: a test asserts that page selection alone never triggers OCR. A CLI warning would help users.

### P3-4 — Duplicate logic
`build_verified_drilling_sequence_for_session_impl` is a near-copy (about 280 lines) of the legacy `main_shell` body, so the two can drift apart. S3-UX-13 should remove the legacy fallback once it delegates.

## 5. Conclusion
All locks hold. Exact boundaries hold at ±1e-6 and ±1 ULP. Guards fail closed with `GuideError` and never raise `AttributeError`. The TOCTOU tamper check holds. OCR runs only when explicitly asked for and stays within its limits. Gates are green.

**PASS (0 / 0 / 1 / 4)**, on the merge-ordering condition in P2-1. Before merging, run the two unattributed failing tests from the partial sweep against both base and HEAD.