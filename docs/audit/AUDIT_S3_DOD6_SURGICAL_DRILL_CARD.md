# S3-DOD6 Surgical Drill Card — Independent Audit

**Audited commit:** `4729d99edbf557f8d35c8fc4809e6ab65392b10e`  
**Parent:** `736b5499962c72c2a882416673a8c431e7bb2d48`  
**Verdict:** **PASS (0 P0 & 0 P1)** — 0 P0, 0 P1, 1 P2, 0 P3

## Scope and repository state

- `HEAD` exactly matches the requested SHA. The worktree was clean before and after the audit commands.
- The commit changes exactly two paths: `ivn/surgical_card_export.py` and `tests/test_s3_dod6_surgical_card_export.py`. Both are Git modifications relative to the parent; there are no other changed paths and no changes under `tests/contracts/`.
- Python 3.9 grammar parsing passed for both files (`ast.parse(..., feature_version=(3, 9))`); neither file contains a bare `except`.
- No clinical case bundle or patient data was used. Evidence is source review and synthetic unit testing only; no Slicer, `real_lower`/`real_upper`, workstation, or clinical validation is claimed.

## Checks

| Area | Result | Evidence |
|---|---|---|
| HTML/SVG injection | PASS | Dynamic text uses `html.escape(..., quote=True)`; SVG is parsed as XML. Adversarial tests inspect HTML/SVG structure, event and URL attributes, and escaped payloads. |
| Depth and drill-stop math | PASS | `total_drilling_depth_mm` is implant length + sleeve offset + sleeve height + lip height + key height. Tip depth and built-in stop are represented separately. Analytic regression cases cover a key and stop height; the stop uses `max(L, L + stop_h - (sleeve_h + lip_h))`. This agrees with `docs/research/R-08_bsr_exhaustion_part1.md` §5.3 and the existing guide-depth decomposition in `ivn/guide.py`. |
| Watermark and fail-closed notices | PASS | Demo/synthetic, research-only, or unverified provenance requires the watermark. Missing drill steps/QC are called out; `BLOCK` QC and drill reach/diameter/depth hazards produce prominent notices. Missing measured values render as “không đo được,” not zero. |
| Vietnamese / UTF-8 | PASS | HTML declares `lang="vi"` and UTF-8; export encodes HTML, SVG, and JSON as UTF-8. Tests check Vietnamese display text and UTF-8 file round-trip. |
| Atomic export / links | PASS | Export stages files, fsyncs staged content, replaces atomically with rollback, and rejects symlink/reparse-point output paths and targets. Tests cover directory-chain links, targets, simulated Windows reparse points, rollback, and all three replacements. |
| PHI / F06 | PASS | Text validation reuses `ivn.phi_f06_guard` and `ivn.report_guard`; manifest metadata receives a nested-payload check. Tests cover PHI/path/DICOM/F06 rejection and zero-echo errors. |
| Focused test command | PASS | Requested `pytest -o addopts='' -q tests/test_s3_dod6_surgical_card_export.py`: **80 passed in 3.84s**. No xdist was used. |
| Portability | PASS | Requested `.venv/bin/python scripts/check_portability.py`: **0 portability violations**. |

## Findings

- **P2 — Whitespace at EOF:** `git diff --check HEAD^ HEAD` reports a new blank line at EOF in `tests/test_s3_dod6_surgical_card_export.py:1227`. This is non-functional and does not affect the verdict.

## Cross-ecosystem notes

The depth/stop implementation and its analytic cases were checked against the BSR-derived formula documented in `R-08` §5.3 and ImplantVN’s existing `drill_depth_mm` implementation. The OSS `Dental-CBCT-Viewer/src/core/guideBuilder.ts` was inspected for guide/sleeve construction context; it does not define this report’s drill-stop depth calculation. No OSS drill-stop formula is claimed as an independent match.
