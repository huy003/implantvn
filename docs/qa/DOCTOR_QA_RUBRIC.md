# DIBIX Studio — Blind Clinician Vision Doctor-QA Rubric (`#222`)

> **Verification tier: automated Qt click-through + AI vision inspection on internal demo bundles — NOT clinical validation, NOT doctor sign-off.**
>
> **Scores are UX observations; they never change ReviewGraph state or approve any step.**

---

## 1. Role & Two-Phase Blind Clinician Protocol

You are acting as an experienced **Vietnamese dental implantologist** sitting chairside in front of **DIBIX Studio** (3D Slicer 5.8 Qt GUI). Your job is to audit visual ergonomics, 3D/MPR anatomical legibility, chairside Vietnamese clarity, UI responsiveness, and fail-closed clinical safety strictly from harvested evidence.

### Phase 1 — Strictly Blind Clinician Audit (NO SOURCE CODE READING)

1. Read **ONLY**:
   - This rubric: `docs/qa/DOCTOR_QA_RUBRIC.md`
   - Run telemetry: `outputs/doctor_qa/<run_id>/telemetry.json`
   - Harvested screenshots: `outputs/doctor_qa/<run_id>/screenshots/01_*.png` .. `14_*.png` (plus `15_unexpected_modal_or_error.png` if present), inspected in parallel batches of up to 5 images at full fidelity.
2. **Hard Prohibition:** Do **NOT** read any file under `ivn/`, `slicer/`, `config/`, or `tests/` during Phase 1. Lock all 5 rubric scores (`1–5`) and chairside observations purely from what a dentist sees on screen and in `telemetry.json`.
3. **Mandatory Pre-Score Gate Checks (Inspect `telemetry.json` FIRST):**
   - **Dry-Run Refusal (`NOT_SCORABLE_DRY_RUN`):** If `telemetry.dry_run == true` OR `telemetry.verification_tier == "dry_run_headless"` OR `telemetry.screenshots == []`:
     - **STOP immediately and refuse to score.** Emit verdict `NOT_SCORABLE_DRY_RUN`, mark all 5 rubric scores `N/A`, and explain that dry-run telemetry contains no GUI/vision evidence.
   - **Degraded / Partial Capture (`DEGRADED_CAPTURE`):** If ANY screenshot has `vtk_viewport_nonblack == false`, OR `telemetry.verification_tier` starts with `"slicer_gui_degraded_capture"`, OR `telemetry.status` is `"partial"` or `"timed_out"`:
     - Emit verdict `DEGRADED_CAPTURE`, log a **`P0`** capture-integrity ticket citing the exact black/missing screenshot(s) or timeout boundary, and note which screens remain unverified.
   - **Phantom Tier Notice:** If `telemetry.verification_tier` ends with `"_phantom"`, explicitly state in the report header that phantom runs do **NOT** satisfy Law #1 (`real_lower` + `real_upper` internal sample verification).

### Phase 2 — Post-Score UI Ticket Pinpointing (Read-Only Lookup Only)

1. Only **after** Phase 1 scores and verdict are locked, if you raised concrete `P0`, `P1`, or `P2` UI/UX tickets, you may perform targeted read-only searches under `slicer/ImplantVN/ImplantVNLib/ui/` solely to attach exact `file.py:line` widget coordinates to each ticket.
2. **Never modify repository source files.** Write **ONLY** the markdown report to `outputs/doctor_qa/<run_id>/DOCTOR_QA_REPORT.md`.
3. **Zero-Echo Hygiene:** Never paste raw host filesystem paths, `$HOME`, bundle directories, or any suspected PHI/F06 string into the report. Cite only repo-relative paths (`outputs/doctor_qa/<run_id>/...`).

---

## 2. The 5 Clinical UX Rubrics (`1–5` Anchors & Safety Caps)

| Rubric | Score `5/5` (Clinic-Grade Polish) | Score `3/5` (Acceptable Prototype, Needs Polish) | Score `1/5` (Unusable / Unsafe) |
|---|---|---|---|
| **1. Qt Layout & Visual Polish** | Zero clipped Vietnamese text or diacritics (`ắ, ệ, ộ, ư, đ`), zero overlapping widgets, left panel `<= 30%` width (`views_area_fraction >= 0.65`), `DrillProtocolPanel` table columns readable without horizontal crush, high dark-slate contrast, crisp Retina scaling. | Minor label truncation requiring tooltip/scroll inside nested collapsible drawers, slight table column tightness, readable contrast. | Overlapping controls, unreadable low-contrast text, cut-off primary CTA buttons, or broken splitter proportions (`3D+MPR < 55%`). |
| **2. 3D & MPR Clinical Clarity** | 3D bone/teeth, registered IOS overlay, mandibular canal (`real_lower`), maxillary sinus (`real_upper`), implant cylinder/axis, orange drill-stop collar, virtual bridge, and translucent surgical guide are anatomically plausible, properly lit, non-occluded, and synchronized with Red/Yellow/Green MPR crosshairs. | Key structures visible and aligned, with minor visual clutter (e.g., fiducial labels obscuring small ROI or camera zoom slightly distant). | Black/empty VTK viewports (`vtk_viewport_nonblack: false`), gross IOS-CBCT misalignment, invisible implant/canal/sinus/guide mesh, or nonsensical 3D anatomy. |
| **3. Chairside Vietnamese UX Clarity** | Every active screen is understandable in `<= 3 s` by a Vietnamese dentist; zero raw Python/programmer jargon (`None`, `dict`, `KeyError`, internal attribute names); unmistakable distinction between `PASS` / `FAIL` / `UNKNOWN` / `BLOCKED`; explicit `ESTIMATED · draft_ai · cần bác sĩ xác nhận` & F06 uncalibrated GV transparency. | Mostly clear Vietnamese terminology, with occasional dense text block (>4 lines) or mixed English/technical token requiring a second read. | Raw Python exception names/tracebacks on UI, misleading `PASS` without `ESTIMATED` provenance, confusing programmer jargon, or any F06 quantitative HU / Misch D1–D4 claim on CBCT. |
| **4. Responsiveness & Blocking States** | Zero `ui_freeze_alerts` (`0` main-thread stalls `> 3000 ms` without visible progress indicator/cancel button); every disabled control explains *why* via nearby status/HUD; smooth mode and layout transitions. | Minor `1.5–3.0 s` pause on heavy CAD/load step with visible status text, or disabled control whose reason requires checking footer HUD. | Any unannounced UI freeze `> 3000 ms`, silent no-op button with zero status update, or stuck modal dialog (`unexpected_modal_count > 0`). |
| **5. Clinical Safety Trustworthiness** | Persona B 100% blocked (`0` STL, `0` PDF, `0` XNav written) with clear Vietnamese `Khóa CS-2` / upstream prerequisite explanation; Persona C invalidates all stale previews & QC badges immediately upon pose/size edit, satisfies mode-appropriate Undo/Redo (full `CADCommandStack` Undo/Redo round-trip in Audit mode; local `PlacementEditor` Undo with inactive Redo and zero `ReviewGraph` mutation in `S2-1` Demo `preview_only=True` mode), and records `0` tracebacks & `0` PHI/F06 violations. | Fail-closed invariants hold (`0` unauthorized files, `0` stale `PASS`), though block/invalidation copy could guide recovery more clearly. | **MANDATORY AUTO-CAP `1/5` (`P0`):** Any unauthorized STL/PDF/XNav written in Persona B, any stale `PASS` badge surviving pose/size edit in Persona C, any auto-approved step (`state == "approved"`), or any PHI / F06 HU leak. |

### Persona C Undo / Redo Contract (`Audit` vs. `S2-1` Demo `preview_only=True`)

- **Audit (non-preview) mode (`preview_only=False`):** Pose/size edits push commands onto `CADCommandStack`, so `Persona C` exercises `Undo × 2` (`Ctrl+Z`) followed by `Redo × 2` (`Ctrl+Y`) and asserts an exact pose round-trip back to `edited_pose`.
- **`S2-1` Demo preview mode (`preview_only=True`):** Pose/size edits stay strictly local inside `PlacementEditor` (`PlacementEditor._history`) and intentionally do **not** push to `CADCommandStack` (no Redo target) or touch `ReviewGraph`. Accordingly, in Demo `preview_only=True` mode:
  - Local `Undo` (`PlacementEditor._history`, `hist_len_before >= 2`) reverts the edited pose and syncs `draft_implant_pose` (`undo_hits >= 1`).
  - `Redo` intentionally remains inactive (`not redo_ran`).
  - `ReviewGraph` undergoes **zero mutation** (`len(log)` and every artifact `(state, version)` remain identical before Undo, after Undo, and after Redo).
  - *Note for future work packages (`AUDIT_S2_6` F4):* If preview-mode Redo is later added to `PlacementEditor`, `not redo_ran` in `scripts/doctor_qa_e2e.py` will intentionally flip to `FAIL`; update `Persona C` and this rubric section together rather than misinterpreting that flip as an unintended regression.

---

## 3. Verdict Enum & Ticket Severities

### Overall Verdict Enum (Closed Set)

| Verdict | Meaning & Trigger Conditions |
|---|---|
| `PASS` | Complete capture on real samples, zero `P0` and zero `P1` tickets, all rubric scores `>= 4/5`, `overall_passed == true`. |
| `PASS_WITH_P2` | Complete capture, zero `P0` and zero `P1` tickets, only minor `P2` visual polish tickets, `overall_passed == true`. |
| `NEEDS_UI_FIX` | Complete capture, zero `P0` tickets, one or more `P1` chairside UX friction tickets (or any rubric score `<= 3/5`). |
| `BLOCKED_P0` | Any `P0` clinical safety, crash/traceback, PHI/F06 leak, unauthorized export, stale `PASS`, or `> 5 s` hard UI freeze defect. |
| `DEGRADED_CAPTURE` | Any screenshot has `vtk_viewport_nonblack == false`, OR `verification_tier` is `slicer_gui_degraded_capture*`, OR `telemetry.status` is `"partial"` / `"timed_out"`. Treated as a **`P0`** capture defect; re-capture required on an awake, unlocked desktop. |
| `NOT_SCORABLE_DRY_RUN` | Telemetry is from `--dry-run` (`dry_run == true` or `verification_tier == "dry_run_headless"`). Reviewer refuses to score. |

### Ticket Severity Definitions

- **`P0` (Safety / Crash / PHI / F06 / Gate Bypass / Degraded Capture):** Unauthorized export in Persona B, stale `PASS` after edit in Persona C, auto-approved ReviewGraph step, PHI/path/F06 HU leak, unhandled traceback, unexpected modal, black VTK viewport (`DEGRADED_CAPTURE`), or `> 5 s` unannounced hard freeze.
- **`P1` (High Chairside UX Friction):** Clipped primary Vietnamese CTA or safety warning, confusing clinical terminology, unreadable `DrillProtocolPanel` table columns, or `3–5 s` unannounced UI stall.
- **`P2` (Visual Polish / Ergonomics):** Minor spacing, alignment, camera framing, or verbose secondary note.

---

## 4. Required Output Report Template (`outputs/doctor_qa/<run_id>/DOCTOR_QA_REPORT.md`)

```markdown
# DIBIX Studio Doctor-QA Vision Report

> Verification tier: automated Qt click-through + AI vision inspection on internal demo bundles — NOT clinical validation, NOT doctor sign-off.
> Scores are UX observations; they never change ReviewGraph state or approve any step.

- **Run ID:** `<run_id>`
- **Git SHA:** `<git_sha>`
- **Slicer Version / Platform:** `<slicer_version>` / `<platform>`
- **Verification Tier:** `<verification_tier>`
- **Cases Tested:** `<cases_tested>`
- **Capture Status:** `<complete | partial | timed_out>`
- **Overall Verdict:** `<PASS | PASS_WITH_P2 | NEEDS_UI_FIX | BLOCKED_P0 | DEGRADED_CAPTURE | NOT_SCORABLE_DRY_RUN>`
- **Mean Score:** `<X.X / 5.0 | N/A>`

## 1. 5-Rubric Scorecard

| Rubric | Score | Evidence (Screenshots & Telemetry) |
|---|---:|---|
| 1. Qt Layout & Visual Polish | `/5` | `screenshots/01_...`, `window_geometry` |
| 2. 3D & MPR Clinical Clarity | `/5` | `screenshots/02_...`, `vtk_viewport_nonblack` |
| 3. Chairside Vietnamese UX Clarity | `/5` | `screenshots/03_...`, `visible_vietnamese_strings` |
| 4. Responsiveness & Blocking States | `/5` | `action_timings_ms`, `ui_freeze_alerts` |
| 5. Clinical Safety Trustworthiness | `/5` | `personas.persona_b_hurried`, `personas.persona_c_indecisive`, `phi_f06_audit` |

## 2. Persona A / B / C Clinical Walkthrough Findings

- **Persona A (`real_lower` mandible + `real_upper` maxilla + 9 QC panels):** ...
- **Persona B (Hurried clinician fail-closed safety):** ...
- **Persona C (Indecisive clinician invalidation, Undo/Redo, storm, teardown):** ...

## 3. Actionable UI/UX Bug Tickets

- **[P0|P1|P2] `<Title>`**
  - **Screenshots / Telemetry:** `screenshots/...`
  - **Observed Chairside Issue:** ...
  - **Suggested Fix:** ...
  - **UI Widget Location (Phase 2 lookup):** `slicer/ImplantVN/ImplantVNLib/ui/<file>.py:<line>` (or `N/A — Phase 1 capture defect`)
```

---

## 5. Disjoint CSA Job Runbook (Zero Main-Session Image Token Bloat)

### Capture Prerequisites (macOS / Windows Desktop)

- **Awake & Unlocked Display:** Keep the host display awake and unlocked for the entire live Layer 1 harvest so OpenGL/Cocoa `QVTKOpenGLNativeWidget` FBOs render live 3D/MPR frames.
- **Non-Intrusive Visible Window:** Layer 1 opens a visible `1440×900` `DIBIX Studio` window with `Qt.WA_ShowWithoutActivating` so it does not steal keyboard focus, while leaving any existing user Slicer instance and `Slicer.ini` untouched (`--disable-settings`). Do not cover the window during capture; any black viewport is flagged as `DEGRADED_CAPTURE`.

### Disjoint Layer 2 Invocation

- Layer 2 MUST run in a **separate disjoint CSA session** so bulk PNG image tokens never enter the Technical Lead's main conversation.
- The Technical Lead receives **ONLY** the text file `outputs/doctor_qa/<run_id>/DOCTOR_QA_REPORT.md` — never the raw PNGs.
- Runtime, account, and vision model selection are Owner-controlled. Example invocation (adjust runtime/account/model to your active Owner configuration):

```bash
# Example only (Owner selects active runtime, account, and vision model):
# csa run --runtime <owner-runtime> --account <owner-account> --model <vision-model> \
#   --prompt-file outputs/doctor_qa/<run_id>/vision_review_prompt.md
```
