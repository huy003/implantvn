# Independent Audit — S3-UX-12 Perfect Chairside Polish

- **Auditor:** Claude Opus 5.5 (High), independent Step 5 session; not the author of the WP.
- **Target:** `AUDIT-S3-UX-12 @ b06c3633` (fix commit `a1ed84ee`, then merged `main`), base `main @ 34dc5e76`.
- **Date:** 20/12/2026.

## VERDICT: **PASS** — P0 0 · P1 0 · P2 0 · P3 2

**Verification tier:** unit/Qt-fake `pytest` on `.venv` (CPython 3.14.6) + Rosetta `PythonSlicer 3.9.10` + 3 static gates + live 3D Slicer 5.8.1 GUI click-through on `real_lower`/`real_upper` (Run #17, harvested by the Lead; I checked the telemetry and screenshots myself). **Not run on Windows. Not clinically validated, and no doctor has signed off.**

## 1. Scope & hard rules

| Check | Result |
|---|---|
| `git diff 34dc5e76..HEAD --name-only` | Exactly 11 files: 7 `slicer/ImplantVN/ImplantVNLib/ui/*.py` + 4 `tests/*.py` |
| Edits to `ivn/`, `tests/contracts/*`, `scripts/doctor_qa_e2e.py` | **0** |
| New bare `except Exception: pass` | **0**. The 4 new `pass` lines are no-op method stubs on Qt fakes in the test file. All new `except`s are narrow: `(AttributeError, RuntimeError, TypeError, ValueError)`. |
| Python 3.9 AST (`ast.parse(feature_version=(3,9))` under PythonSlicer 3.9.10) | 11/11 parse |

## 2. Clinical-safety preservation (read line by line)

- **`DrillProtocolPanel.status`** (`drill_protocol_panel.py:131-175`, `:1022-1032`): the PASS/FAIL branch puts 4 lines inline: `ESTIMATED · … · cần BS xác nhận`, the QC summary, `Giả định RPM <n> & tưới nguội (chưa đo)`, and `CHƯA kiểm dẫn hướng`. The tooltip carries `title_vi + Nguồn + qc_line_vi`, which includes the full `_EXPECTED_DISCLOSURE_800`; `test_v2_193:665,690` asserts this. `_clear_all` also clears the tooltip, so no stale disclosure is left behind. Screenshot `08_…drill_sequence…png` shows the 4 lines on `real_lower`. **OK.**
- **`format_clinician_qc_text`** (`case_qc_dashboard.py:2342-2395`):
  - The new exact-match replacement runs first. It turns `"…đúng chuẩn F06"` into `"Ảnh CBCT đã gắn nhãn giá trị xám chưa hiệu chuẩn"`, with no repetition and no F06.
  - The canonical dict entry at `:172` is untouched.
  - The new regex `(?<![A-Za-z0-9_-])F06(?![A-Za-z0-9_-])` leaves `F06-B` and `F06_BLOCKED` intact and still strips a bare `F06`, `(F06)`, and `F06.`.
  - Screenshot `10_…audit_tab.png` shows the concise card.
  - **OK.**
- **Card height** (`case_qc_dashboard.py:2682-2725`): tries the `QRect` overload first, falls back to the 6-argument form, and uses 24 px headroom. Both overloads are covered by tests. **OK.**
- **Opposing ghost** (`multi_implant_panel.py:2007-2023`, `:2083-2105`): there is no longer any `SetName`, so the user's MRML name and the registration provenance are preserved. Restore calls `RemoveAttribute("ImplantVN.LegendVi")`. Old 6-tuples still unpack safely (`saved[0..4]`). Nothing in `slicer/` or `scripts/` read the old name. **OK.**
- **`_preview_stage_gen`** (`guide_export_panel.py:999-1024`, `:2216-2241`, `:3087`, `:3137-3150`, `:3182`):
  - `_on_preview` calls `_clear_preview()`, which bumps the generation, before it reads `stage_gen` and submits the worker.
  - Both cancel and finish bump the generation.
  - The worker only writes `_preview_stage_text` under a `Lock`, and only when its generation matches. It never touches Qt or MRML.
  - The Qt label is updated only from the main-thread `QTimer` (`_finish_preview`).
  - **OK.**
- **`draft_ai` mapping**: the visible labels in `implant_edit.py` (including the three error paths) and `sinus_panel.py` (note, error, result) now say `bản nháp chưa duyệt`. Raw `draft_ai` is kept in the sinus `toolTip` and in the backend dicts. The insertion copy now reads `(di chuột xem tọa độ trục hướng lắp)`, and the tooltip still shows the LPS vector. **OK.**

## 3. Test & gate evidence (run by this auditor)

| Run | Suites | Result |
|---|---|---|
| `.venv` pytest `-o addopts=""` (serial, `ivn` resolved to this worktree) | s3_ux_12, s3_ux_11, s3_ux_10, s3_ux_9, s3_ux_8, v2_106, v2_193, v2_195, s2_3, hotfix_live_gui | **403 passed, 0 failed** (259.9 s) |
| Rosetta `PythonSlicer 3.9.10` (`arch -x86_64`, UTF-8, `PY_CACHED`) | s3_ux_12, s3_ux_11, s3_ux_10, s3_ux_9, v2_193, hotfix_live_gui | **135 passed, 0 failed** (11.8 s) |
| `check_windows_readiness.py --strict` | — | 373 files, **0 findings** |
| `check_portability.py` | — | **0 violations** |
| `check_wp_gate.py --wp S3-UX-12` | — | **OK** |

The `test_s2_3` failure that the author's DONE note calls "pre-existing" does not happen at `b06c3633`. The merged `#131` already fixed it.

## 4. Live Run #17 evidence

I checked `outputs/doctor_qa/live_run17_b06c3633/telemetry.json` directly:
- `git_sha=b06c3633`, `status=complete`, `overall_passed=true`, tier `slicer_gui_real_samples_full`, Slicer 5.8.1, darwin, cases `real_lower` + `real_upper`.
- 14/14 screenshots have a non-black viewport. `ui_freeze_alerts=[]`, all error counters are 0, and the PHI/F06 audit found 0/0 violations over 259 strings.
- Personas A, B and C all passed.

`DOCTOR_QA_REPORT.md` gives `PASS_WITH_P2` at 4.4/5.0. Its 4 P2s are new cosmetic items (sinus camera zoom, unbadged status rows, residual English drill tokens and `%` precision, form spacing). None of them repeats a Run #16 ticket.

One caveat: `visible_vietnamese_strings` in the telemetry is captured only at the welcome screen, so it is not evidence for the new strings. I confirmed those from screenshots `08` (drill status), `10` (QC card) and `13` (Audit buttons 1–9 with no `…`, including `7. Đặt trụ & Máng phẫu thuật [Khóa]`).

## 5. Findings

- **[P3-1] The compact drill status works out PASS/FAIL on its own instead of following the canonical formatter** (`drill_protocol_panel.py:144-166`).
  - The canonical formatter returns UNKNOWN in some cases. The compact text does not, as this probe shows:
    - Canonical says UNKNOWN for `FAIL` with empty or foreign `blocking_reasons`. Compact shows `FAIL (BLOCKED)` / `FAIL (NOT_ALLOWED)`.
    - Canonical says UNKNOWN for an invalid `preset_source` token. Compact would show `PASS`.
  - Production cannot reach this today: the preset loader rejects bad tokens (`drill_sequence_qc_step.py:1114`), and the diagnostics only emit `_REASON_ORDER` codes.
  - Fix: show the UNKNOWN branch whenever `qc_line_vi` starts with `_UNKNOWN_QC_STATUS`.
  - Non-blocking.
- **[P3-2] The Audit short title for Step 7 changes its meaning** (`main_shell.py:600`).
  - The step's full title is "Ứng viên Implant, Thiếu xương & Mô phỏng ghép" (implant candidates, bone deficiency, graft simulation). The short button title is `Đặt trụ & Máng phẫu thuật` (implant placement & surgical guide).
  - It matches the panels shown in Step 7, but in Clinical Audit mode it drops the gated `augmentation_plan` (graft) decision and names the guide, which is not a Step 7 ReviewGraph artifact.
  - The full title stays in the `toolTip`.
  - Suggest `Ứng viên trụ & Ghép xương` (24 chars).
  - Non-blocking.

## 6. Recommendation

The WP can be merged into `main`. Fold P3-1 and P3-2 into the next UX polish WP. Before anyone treats this WP as clinically done, it still needs a Windows workstation run and a clinician's acceptance.
