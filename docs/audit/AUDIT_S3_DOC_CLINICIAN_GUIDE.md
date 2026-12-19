# Independent audit: S3-DOC-CLINICIAN-GUIDE

**Audited commit:** `3e0ebbc92ddf024d3d011fc9c3ceb0c436672293` (`team/S3-DOC-CLINICIAN-GUIDE`)

**Scope:** `docs/manual/DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md` and the two accompanying Stage 3 manuals. Read-only review of source and tests; this report is the only file written by the auditor.

## Verdict

**VERDICT: R3 PASS — P0: 0 · P1: 0 · P2: 0 · P3: 0**

The exact SHA, clean-room, contract-test, changed-Python, and portability checks pass. The guide contains two material overclaims about clinician identity and complete PHI removal. These conflict with live implementation limits and block a PASS under the requested `0 P0 / 0 P1` rule.

## Findings

### P1 — Software does not authenticate that the approving actor is a clinician

The guide says only a clinician can review/sign (`DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md:18`) and describes CS-2 as requiring a valid real-clinician identity (`:377–380`). In the live workflow, `assert_human_clinician` delegates to `is_ai_actor`; it rejects AI-like/invalid strings but accepts an ordinary human-looking string without checking an authenticated user or reviewer registry (`slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py:131`). The export path similarly screens AI actors (`slicer/ImplantVN/ImplantVNLib/logic/real_plan.py:98`). This is an actor-label safeguard, not proof of who is operating the workstation. The wording should describe the implemented check or the product must add an authenticated clinician identity control.

### P1 — “Zero-PHI” and absolute de-identification claims exceed the implemented scanner

The guide states that the UI, session, and reports pass a DICOM PS3.15 filter and do not display identifiers or local paths (`DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md:27–29`), and says the PDF contains “absolutely no PHI” (`:381`). The PDF implementation describes its PHI checks as pattern-based, best-effort scans that do not replace full de-identification or human review (`ivn/report_pdf.py:14–22`). Therefore the guide cannot promise complete PHI removal. Qualify this as pattern-based screening and retain the local-only handling rule; do not state a complete de-identification guarantee.

### P2 — The manual attributes all PDF text to `report_guard`, but that is not the production path

The guide says all PDF text passes through `ivn.report_guard` and every number must match the case JSON (`DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md:381`). `report_guard` is applied to narrative text; the production real-report path constructs sections in `real_plan.py` and sends them to `render_sections_pdf`, which performs other schema/PHI/F06 checks but does not route every string through `report_guard` (`slicer/ImplantVN/ImplantVNLib/logic/real_plan.py:547–589`, `ivn/report_pdf.py:672`). Describe the distinct checks accurately rather than claiming a single guard covers all PDF text.

### P1 — Documented vendor-catalog commissioning command and watermarks do not match live files

The deployment guide instructs admins to run `scripts/import_vendor_catalog.py init-templates` and says it copies four forms from `config/catalogs/templates/` (`DIBIX_CLINIC_DEPLOYMENT_WINDOWS_VI.md:157–173`), but neither that script nor the template directory exists in this checkout. The available `ivn.catalog.generate_commercial_catalog_template()` creates two JSON templates in a caller-selected directory, not four CSV/JSON forms. The same section claims every bundled sample has `is_template: true` and `human_verified: false` (`:157`); the tracked `config/catalogs/SYNTHETIC.json` instead has `catalog_kind: SYNTHETIC_DEMO`, `not_real_clinical_products: true`, and a synthetic-only note, with no `is_template` or `human_verified` fields. Correct the commissioning steps and distinguish actual synthetic-catalog markers from generated-template markers before relying on these instructions for CS-2 unlock.

## Checks and cross-checks

- **Exact HEAD:** PASS — `git rev-parse HEAD` equals the audited SHA above.
- **Clean-room:** PASS — working tree was clean before writing this audit; no source or test file was edited.
- **Contract tests:** PASS — `git diff --name-only 0f42418e..HEAD -- tests/contracts/` is empty.
- **Changed Python / Python 3.9 AST / bare `except`:** PASS — the commit changes no `.py` files, so there is no changed Python source to parse or inspect for bare handlers.
- **Focused pytest:** No matching `tests/*clinician*` or `tests/*manual*` files exist, and the commit diff contains no test file. The requested zsh glob therefore failed expansion (`no matches found`) before pytest could collect tests. No unrelated test file was substituted.
- **Portability:** PASS — `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py` returned `OK: 0 portability violations found.`
- **Sinus provenance:** PASS — the guide accurately says `sinus_bsr_observed.json` is `preset_source: "ivn_synthetic_check"`, `ESTIMATED`, requires clinician confirmation, and that BSR K5 supplies no sinus thresholds. This matches the preset and `sinus_step.py`; K5 dossier is consistent with the stated BSR limitation.
- **F06:** PASS — the guide distinguishes uncalibrated GV from quantitative HU / D1–D4 and disclaims torque/ISQ inference from CBCT; this matches `ivn/bone_quality.py` and the sinus/measurement code paths reviewed.
- **Flush shoulder:** PASS — the deployment text says `ivn/drill_protocol.py` rejects a drill when `working_length_mm <= exact_total` using exact decimal fractions. The live implementation does this at `ivn/drill_protocol.py:190–193`; it also accurately distinguishes the less-strict catalog validation and labels the separate error code as pending.
- **Synthetic vendor watermark:** The tracked synthetic catalog has its explicit synthetic / non-clinical marker; generated commercial templates carry separate placeholder/unverified flags. The deployment instructions incorrectly conflate their field sets and refer to absent source files (P1 above).
- **BSR/OSS spot-check:** Read BSR K5 dossier, coverage manifest, SQLite schema, analysis outputs/log inventory, and archive metadata; read the OSS implementation `opensource/dentistry-implant-planner/dentistry/ridge.py`. No conflicting evidence was found for the sinus-provenance statement. The archive was inspected by listing metadata only; no raw binary or pseudocode was copied into this repository.

## Verification level

Documentation/source audit only. No `PythonSlicer` run, real sample processing, Windows workstation validation, or clinical acceptance was performed as part of this document-only audit.

## R2 delta re-audit (`3e0ebbc9..54f31bd2`)

**R2 VERDICT: FAIL — P0: 0 · P1: 1 · P2: 0 · P3: 0**

Reviewed the delta only. HEAD is `54f31bd2d468db3b7f70e43c7e89e54155c2c3b4`, as requested. The delta touches only the three manual documents; it has no Python/code changes and no `tests/contracts/` changes. `scripts/check_portability.py` passes with `OK: 0 portability violations found.`

### Closure status for prior findings

- **P1 actor identity: CLOSED.** The clinician guide now says the gate screens actor labels and does not authenticate the person at the workstation (`DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md:15, 377`).
- **P1 PHI completeness: OPEN.** The revised PHI sections accurately describe best-effort pattern scanning and disclaim complete de-identification. However, the clinician guide still says the `.ivnsess.json` file “never” stores patient information (`DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md:365`), and the demo-script voiceover still says the session file “does not contain PHI” (`DIBIX_DEMO_SCRIPT_VI.md:111`). Those absolute statements contradict the new caveat and the implementation’s best-effort limits (`ivn/report_pdf.py:14–22`). Remove or qualify both claims for closure.
- **P1 vendor catalog / watermark: CLOSED.** Deployment instructions now identify the absent import script and template directory, accurately distinguish the tracked synthetic catalog’s fields from generated-template markers, and use the actual `check_l6_data_readiness.py --generate-catalog-template` interface (`DIBIX_CLINIC_DEPLOYMENT_WINDOWS_VI.md:157–177`). The demo script likewise gives the current command and limitations (`DIBIX_DEMO_SCRIPT_VI.md:151`).
- **P2 `report_guard` coverage: CLOSED.** The clinician guide distinguishes narrative-only use from production and draft PDF section screening and labels PHI screening best-effort (`DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md:381–386`).

### R2 checks

- Exact requested HEAD: PASS.
- Delta scope: only `docs/manual/DIBIX_CLINIC_DEPLOYMENT_WINDOWS_VI.md`, `docs/manual/DIBIX_DEMO_SCRIPT_VI.md`, and `docs/manual/DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md` changed; zero code/Python changes and zero `tests/contracts/` changes.
- Portability: PASS — `OK: 0 portability violations found.`
- No code or test files were edited. The audit report is the only file written in this re-audit.

## R3 delta re-audit (`54f31bd2..e7a27671`)

**R3 VERDICT: PASS — P0: 0 · P1: 0 · P2: 0 · P3: 0**

Verified exact HEAD `e7a27671582dc143ea4eaee22979967f350a0b3c`. The delta is exactly three manual-document edits (`+3/-3` lines); it contains zero code/Python changes and zero `tests/contracts/` edits.

The remaining saved-session PHI wording is closed. The clinician guide now describes `.ivnsess.json` as using best-effort pattern screening, explicitly says it does not guarantee full de-identification, and assigns local retention and manual review responsibility to the clinician (`DIBIX_IMPLANT_CLINICIAN_MANUAL_VI.md:365`). The demo voiceover now uses the same best-effort qualification and local-review requirement (`DIBIX_DEMO_SCRIPT_VI.md:111`). A search across all three manuals found no remaining absolute “no PHI” / “không bao giờ lưu” claim about saved sessions.

`/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py` returned **`OK: 0 portability violations found.`** No code or test files were edited and no commit was made.
