# Independent Audit — S3-CAT-4 Export Gate Wiring

**Audited revision:** `c04566201a9a077141e6f4ffcbcd60f0510357cd` (`c0456620`)

**Comparison base:** `95853c4b`

**VERDICT: PASS (0 P0 & 0 P1)**

**Finding counts:** P0 0 · P1 0 · P2 0 · P3 0

## Scope and hygiene

- `HEAD` exactly matches the requested revision.
- Diff against `95853c4b` contains exactly five files: `real_plan.py`, `real_unlock.py`, `main_shell.py`, the new S3-CAT-4 export gate tests, and `test_v2_166_slicer_ui_governance_and_export_p0_hotfix.py`.
- No `tests/contracts/*` paths changed.
- No assertion lines changed in the v2.166 test file. Its fixture was upgraded from legacy `drill_kits` to canonical provenance-backed `drill_kit` data; the existing assertions remain intact.
- All five changed Python files parse with Python 3.9 grammar. No bare `except:` handlers were found in the changed implementation or test files.
- `git diff --check` passed.

## Export gate review

- Export sequence construction and the downstream real-catalog match both require `validate_commercial_catalog_bundle(..., strict_provenance=True)` and require `valid is True`, `status == "READY_FOR_L6"`, and `clinic_unlock_allowed is True`.
- Strict provenance is bound to the sequence through exact `document_revision` and lowercase 64-character `document_pdf_sha256` equality. `human_verified` and its verifier metadata are enforced by the strict catalog validator.
- The canonical path rejects mixed `drill_kit` + `drill_kits`; the UI builder also rejects legacy `drill_kits` for canonical export. The legacy path remains isolated in the real-plan matcher for compatibility and cannot satisfy the canonical READY_FOR_L6 path by schema downgrade.
- Registry catalog bytes are checked against the registered SHA-256, and catalog bytes are reread after validation/matching to detect replacement during the operation. The single-catalog path also compares bytes before and after processing.
- With multiple registry entries and no `active_kit_ref`, implicit lookup fails closed. An explicit `selected_kit_ref` is accepted only when that exact registered entry resolves and passes the same export/provenance checks; tests cover both outcomes. A single-entry registry can resolve its sole entry without an active ref.

## Verification results

- Prescribed pytest command: **168 passed in 98.35s**.
- `scripts/check_portability.py`: **0 portability violations**.
- `scripts/check_windows_readiness.py --strict`: **347 files, 0 findings**.
- Python 3.9 AST and bare-except scan: **PASS**.

## Verification boundary

This audit verified the requested automated code and test checks. It does not claim execution in 3D Slicer on `real_lower` / `real_upper`, Windows workstation validation, or clinical acceptance. The project remains an internal prototype and is not validated for treatment use.
