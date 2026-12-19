# Independent audit: S3-WIRE-1 Intake Preflight UI

**Target:** `534a54711594bdf578fafd2a663ed080651c3758` (`534a5471`)

**VERDICT: PASS (0 P0 & 0 P1)**

Severity counts: **P0 0 · P1 0 · P2 0 · P3 0**.

## Scope and change boundary

- `HEAD` equals the requested SHA `534a5471`.
- Compared with `c89d7d09`, exactly three paths changed: `slicer/ImplantVN/ImplantVNLib/ui/mesh_io_panel.py`, `slicer/ImplantVN/ImplantVNLib/ui/real_setup_dialog.py`, and `tests/test_s3_wire_1_intake_preflight_ui.py`.
- No changes to `main_shell.py`, `ivn/*`, or `tests/contracts/*` were present in the target diff.
- `git diff --check c89d7d09..534a5471` reported no whitespace errors.
- The three owned Python files parse with `ast.parse(..., feature_version=(3, 9))`; inspection found no bare `except:` clauses.

## Security and fail-closed review

- Preflight cards render plain text. Dynamic diagnostic text passes through `sanitize_preflight_display_text`; paths, filenames, dotted UIDs, PHI, and quantitative HU/GV or bone-class claims are masked. DICOM metrics use validated numeric fields and closed identifiers; F06 remains explicitly locked as uncalibrated pending clinician confirmation.
- DICOM scanning rejects symlink/reparse prefixes and non-regular entries. Malformed files and slices missing `ImagePositionPatient` produce explicit WARN codes when other valid slices remain; if no valid slices remain, preflight blocks. Symlinks in a scanned directory block. Multi-series data requires explicit candidate selection.
- IOS input rejects symlink/reparse paths, unsupported extensions, non-regular files, and invalid geometry. Invalid or failed reports block and disable repair. Repair previews are separate copies; apply/revert lifecycle checks are present, and the test verifies the original arrays remain unchanged.
- Preflight is diagnostic only: the Step 1 dialog test confirms a PASS does not enable save or unlock the clinic gate. `ReviewGraph` remains untouched in the mesh panel test.
- PythonQt access helpers support callable methods and non-callable properties, tolerate destroyed objects, and use item-data fallback. The audited UI tests cover both property-style and method-style values.

## Verification

Command:

```text
PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts='' -q tests/test_s3_wire_1_intake_preflight_ui.py tests/test_s3_dod1_clinic_intake_hardening.py tests/test_v2_222_doctor_qa_e2e.py
```

Result: **90 passed, 2 warnings in 5.04s**. Both warnings are expected notices that one degenerate test face was retained for mesh QC.

```text
/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py
OK: 0 portability violations found.

/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py --strict
Windows readiness: 369 files, 0 findings (strict)
```

## Limits

This audit ran the requested local tests and static readiness checks. It did not run inside 3D Slicer/PythonSlicer or against the `real_lower` / `real_upper` bundles; it therefore makes no claim of real-case or clinical validation.
