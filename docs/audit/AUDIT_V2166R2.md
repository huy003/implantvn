VERDICT: PASS

Audited Commit SHA: 468cebb2
Main Base SHA: 446ec97c
Finding Counts: P0: 0 | P1: 0 | P2: 1 | P3: 1

---

## Executive Sign-Off Summary

- **MERGE APPROVED (`VERDICT: PASS`):** Commit `468cebb2` (`468cebb2adb99125158a419b6595ef0dd0eeb6c0`) structurally closes **all 5 remaining findings** from `docs/audit/AUDIT_V2166R.md` (`0 P0, 2 P1, 2 P2, 1 P3`) and preserves full closure of **all 9 baseline findings** from `docs/audit/AUDIT_V2166.md` (`2 P0, 3 P1, 3 P2, 1 P3`), with zero contract-test modifications (`tests/contracts/` diff empty) and a conflict-free `git merge-tree` against live `main @ 446ec97c` (`446ec97c3ee244a45fab6c638d651df704d2570d`).
- **Dual-runtime & real-case verification:**
  - `.venv` (`Python 3.14.6`): `575 passed, 4 skipped` across `tests/test_v2_166_slicer_ui_governance_and_export_p0_hotfix.py` and all 35 suites in `slicer/ImplantVN/tests/`.
  - Adversarial clinical-safety & TOCTOU probe executed under **both** `.venv` (`Python 3.14.6`) and headless `~/Applications/Slicer.app/Contents/bin/PythonSlicer` (`Python 3.9.10`), confirming `ivn.__file__` and `ImplantVNLib.__file__` resolve inside `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2166` and verifying both real BlueSky sample bundles **`real_lower` (`(450, 550, 550)`, `mandible`)** and **`real_upper` (`(262, 394, 394)`, `maxilla`)** end-to-end.
- **Residual non-blocking items (`0 P0, 0 P1, 1 P2, 1 P3`):** Fresh adversarial probing found zero clinical-safety gate bypasses, zero `ReviewGraph` mutability leaks, and zero export deadlocks/unlocks. Two defense-in-depth UI status sanitization items (`P2-1` in `DecisionPanelWidget._show_error` on mid-commit EKB write failure; `P3-1` for exotic multi-apostrophe/unquoted-semicolon path strings) are recorded below for optional follow-up hardening.

---

## Replay Disposition Matrix — All `AUDIT_V2166R.md` Findings (`0 P0 · 2 P1 · 2 P2 · 1 P3`)

| Prior ID | Scope | R3 Sign-Off Status | Structural Verification Notes |
| :--- | :--- | :--- | :--- |
| `P1-1` | `_sanitize_ui_status_text()` leaks (`'`, `()`, `,`, dotted dirs, `>7` words, DICOM/F06) + missed exception handlers | **CLOSED** | `chairside_panel.py:15-170` handles single/double-quoted paths with internal apostrophes (`Dr O'Connor`, `Patients' Files`), two-file `OSError`, parentheses, commas, `<=65`-word segments, allowlisted clinical extensions (`Dr.Nguyen.VanA -> <dir>`, `Nguyen Van A (1985).pdf -> <file>`), `(0010,xxxx)` / `PatientName=` / `NGUYEN^VAN^A`, VN phone/CCCD, emails, and F06 HU/Hounsfield/Misch/D1–D4 tokens (`0.07–0.15 ms` on 600-char pathological input; 0 false positives on HUD/policy strings). All 9 cited handlers in `guide_export_panel.py`, `sinus_panel.py`, `studio_chrome.py`, and `decision_panel.py` route through `_sanitize_ui_status_text()`. *(See `P2-1` / `P3-1` for residual widget/edge notes.)* |
| `P1-2` | `GuideWindowPanel._live()` & `_window_edit_block_reason()` omit `step_available(7)` and `is_ai_actor(actor)` | **CLOSED** | `guide_window_panel.py:212-220, 368-375, 396-399` enforce `not is_ai_actor(self._actor(guide))`, `is_real() is True`, and `step_avail(7) is True`. Verified across all 7 actions (`_mark`, `on_add`, `on_apply_size`, `on_remove`, `on_auto`, `on_build`, `on_export`) plus mid-flight `_poll()` TOCTOU gate revocation (`codex`, `claude-opus`, `gemini-carbon`, `antigravity`, `deskCodex6`, `BSAssistant12`, `""`). Unlocked Step 7 + human `BAC-SI-TAI-MAY` control still edits cleanly. |
| `P2-1` | Non-boolean gate/approval tokens (`0`, `1`, `"no"`, `"blocked"`, `[True]`) fail open across 6 UI panels | **CLOSED** | Exact `is True` / `is not True` checks enforced in `studio_chrome.py:382, 519-520, 548`, `guide_export_panel.py:1069`, `guide_window_panel.py:215, 219, 371, 374, 399, 402, 412, 415`, `reslice_measure_panel.py:225`, `ios_close_panel.py:60`, and `sinus_panel.py:270, 468`. All non-`bool` truthy/falsy tokens fail closed. |
| `P2-2` | `DecisionPanelPresenter` E4 raw `{c!r}`/`{cid!r}` echo + `SinusPanel._toggle_draft()` inactive `_invalidate()` | **CLOSED** | `decision_panel.py:736, 739, 755, 789, 802, 806, 811` emit fixed zero-echo Vietnamese diagnostics; `sinus_panel.py:171-178` enforces `active = self._active is True`, hides `direction`, stops placement, and returns without calling `_invalidate()`. |
| `P3-1` | `decision_panel.py` `_HAS_QT` fails under headless `PythonSlicer` | **CLOSED** | `decision_panel.py:48` checks `hasattr(qt, "QWidget") and hasattr(ctk, "ctkCollapsibleButton")`. Directly verified under headless `PythonSlicer 3.9.10`: `_HAS_QT is False` and `DecisionPanelPlaceholder().widget is None` without `AttributeError`. |

*(Baseline `AUDIT_V2166.md` items `P0-1`, `P0-2`, `P1-1`, `P2-2`, `P2-3`, `P3-1` also re-verified closed with zero regressions, including `ResliceMeasureStep.save_assessment()` blocking direct logic-level calls under `is_intake_blocked=True` and all 5 template/synthetic/PHI catalogs failing closed with `MISSING_KIT` on both `real_lower` and `real_upper`.)*

---

## Exact Commands & Verification Outputs

### 1. Git Integrity & Merge Compatibility
```bash
GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null git rev-parse HEAD main
# Output:
# 468cebb2adb99125158a419b6595ef0dd0eeb6c0
# 446ec97c3ee244a45fab6c638d651df704d2570d

GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null git diff --stat main...HEAD -- tests/contracts/
# Output: (empty, exit 0)

GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null git merge-tree --write-tree main HEAD
# Output:
# cb8843975bf02d739d2c0151d07759e5f3b82128   (exit 0, zero conflicts)
```

### 2. Static, Portability, Windows Readiness, WP Gate & Python 3.9 AST Gates
```bash
/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py ivn slicer scripts
# Output: OK: 0 portability violations found.

/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py ivn slicer scripts
# Output: Windows readiness: 274 files, 0 findings (advisory)

GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null git diff --check main...HEAD
# Output: (empty, exit 0)

/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -c "import ast, pathlib; files = sorted(list(pathlib.Path('ivn').rglob('*.py')) + list(pathlib.Path('slicer').rglob('*.py')) + list(pathlib.Path('scripts').rglob('*.py')) + list(pathlib.Path('tests').glob('test_v2_166*.py'))); [ast.parse(f.read_text(encoding='utf-8'), filename=str(f), feature_version=(3, 9)) for f in files]; print(f'AST_39_OK ({len(files)} files)')"
# Output: AST_39_OK (275 files)

GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --wp V2-166
# Output: OK: WP V2-166 passed anti-shortcut & anti-overfit gate.
```

### 3. `.venv` (`Python 3.14.6`) Pytest Verification
*(Note: inside the macOS Seatbelt sandbox, `resource_guard.py` cannot spawn setuid `/usr/bin/top` (`PermissionError: [Errno 1] Operation not permitted: 'top'`) and external reviewer auth for `BypassSandbox` was expired; commands were therefore executed sequentially with `resource_guard.py`'s exact `THREAD_CAP_ENV` thread caps.)*
```bash
IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles \
PYTHONPATH=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2166:/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2166/slicer/ImplantVN \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 PYTHONUTF8=1 \
/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -q -n 2 --dist loadfile \
  tests/test_v2_166_slicer_ui_governance_and_export_p0_hotfix.py slicer/ImplantVN/tests/
# Output:
# 575 passed, 4 skipped, 3 warnings in 169.46s (0:02:49)
```

### 4. Dual-Runtime Adversarial & Real-Bundle (`real_lower`, `real_upper`) Probes
Executed sequentially with `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `THREAD_CAP_ENV`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, and `PYTHONPATH="/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2166:/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2166/slicer/ImplantVN"`:

- **Runtime 1 — `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python` (`3.14.6`):**
  - `ivn.__file__`: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2166/ivn/__init__.py`
  - `ImplantVNLib.__file__`: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2166/slicer/ImplantVN/ImplantVNLib/__init__.py`
  - `imported_modules=18`, `bare_except_pass_count=0`, `prior_vectors_passed=9`, `redos_elapsed_ms=0.07`, `guide_window_toctou_blocked=True`, `reslice_panel_blocked=True`, `direct_logic_step_while_intake_blocked="BLOCKED (ResliceMeasureError)"`.
  - `real_lower` (`shape=(450, 550, 550)`, `mandible`, `has_matplotlib=True`): `good_seq_kit_ref="VEND-KIT-1"`, `good_pdf_enabled=True`, `good_pdf_written=True`, `all_5_unsafe_catalogs_blocked=True`, `review_graph_immutable=True`.
  - `real_upper` (`shape=(262, 394, 394)`, `maxilla`, `has_matplotlib=True`): `good_seq_kit_ref="VEND-KIT-1"`, `good_pdf_enabled=True`, `good_pdf_written=True`, `all_5_unsafe_catalogs_blocked=True`, `review_graph_immutable=True`.
- **Runtime 2 — `/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer` (`3.9.10`):**
  - `ivn.__file__`: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2166/ivn/__init__.py`
  - `ImplantVNLib.__file__`: `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2166/slicer/ImplantVN/ImplantVNLib/__init__.py`
  - `imported_modules=18`, `bare_except_pass_count=0`, `decision_panel_has_qt=False`, `placeholder_widget_is_none=True`, `prior_vectors_passed=9`, `redos_elapsed_ms=0.151`, `guide_window_toctou_blocked=True`, `reslice_panel_blocked=True`.
  - `real_lower` (`shape=(450, 550, 550)`, `mandible`) & `real_upper` (`shape=(262, 394, 394)`, `maxilla`): `good_seq_kit_ref="VEND-KIT-1"`, `good_pdf_enabled=True`, `good_pdf_written=True`, `all_5_unsafe_catalogs_blocked=True`, `review_graph_immutable=True`.

---

## Non-Blocking Findings — P2 (1) & P3 (1)

### `P2-1` — `DecisionPanelWidget._show_error()` Overwrites Sanitized Presenter `E3` Banner With Unsanitized `str(exc)` on Commit Error

- **Files & Lines:** `slicer/ImplantVN/ImplantVNLib/decision_panel.py:1481-1484, 1530-1532, 1606-1608, 1900-1927`
- **Details & Repro:**
  - `468cebb2` sanitized `KnowledgeError` text inside `DecisionPanelPresenter.approve()` (`:1531`) and `reject_all()` (`:1607`) when appending to `self.banners`, and then re-raised the original `KnowledgeError`.
  - However, `DecisionPanelWidget._on_approve()` (`:1910-1911`) and `_on_reject_all()` (`:1922-1923`) catch `(DecisionPanelError, KnowledgeError, ReviewError) as exc` and call `self._show_error(str(exc))` (`:1925-1927`), which writes `f"LỖI: {message}"` directly onto `self._banners_label` without `_sanitize_ui_text(message)` (and without catching `OSError` if `ekb.jsonl` becomes read-only on append; `before_approve()` exceptions at `:1481-1484` and invalid `overall_code` at `:1571-1573` also pass raw text).
  - **Why non-blocking (P2):** Fail-closed safety holds 100% (`ReviewGraph` is not transitioned and `step9_unlocked` stays `False`), and production `KnowledgeBase.for_case()` (`ivn/knowledge/store.py:265-275`) already rejects non-`IVN-*` case directories at startup before `DecisionPanelWidget` becomes interactive.
  - **Observed under `.venv 3.14.6` & `PythonSlicer 3.9.10`:**
    ```text
    presenter.banners[-1]["message"] == "Ghi kho tri thức thất bại (fail-closed): không đọc được kho tri thức: [Errno 13] Permission denied: 'ekb.jsonl'"
    widget._banners_label.text       == "LỖI: không đọc được kho tri thức: [Errno 13] Permission denied: '/var/folders/.../Dr O'Connor/Nguyen Van A/ekb.jsonl'"
    ```
- **Remediation:** In `DecisionPanelWidget._show_error()` (`decision_panel.py:1925-1927`), sanitize with `self._banners_label.setText(f"LỖI: {_sanitize_ui_text(message)}")`, catch `OSError` alongside `KnowledgeError` in `approve()`/`reject_all()`, and replace raw `{overall_code!r}` at `:1572` with a fixed diagnostic.

### `P3-1` — Minor Edge Shapes in `_sanitize_ui_status_text()` for Multi-Apostrophe Single-Quoted Paths and Unquoted Semicolons

- **Files & Lines:** `slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py:15, 49-54, 72-80`
- **Details & Repro:**
  - Single-apostrophe paths (`Dr O'Connor`, `Patients' Files`), curly apostrophes (`Dr O’Connor`), and two-file `OSError` (`'src.stl' -> 'dst.stl'`) are scrubbed cleanly.
  - Two exotic shapes remain partially unredacted:
    1. A single-quoted path containing **two or more** apostrophes on the same path where an earlier apostrophe is followed by whitespace/punctuation (`"[Errno 13] Permission denied: 'C:\\Users\\Doctors' Clinic\\Dr O'Connor\\Nguyen Van A\\report.pdf'"` -> `"[Errno 13] Permission denied: '<dir>' Clinic\\Dr O'Connor\\Nguyen Van A\\report.pdf'"`), because `_SINGLE_QUOTED_PATH_RE`'s lookahead (`:52`) uses `[^\r\n'\"]*`.
    2. An unquoted path containing a literal `;` (`r"Lưu C:\Users\DrAn\Patients\Case1;NguyenVanA\guide.stl"` -> `r"Lưu <dir>;NguyenVanA\guide.stl"`, whereas single-quoted `'...Case1;NguyenVanA...'` scrubs cleanly to `'guide.stl'`), because `;` is excluded from `_PATH_SEG_WORD` to preserve semicolon-delimited Step-9 blocker lists.
- **Remediation:** Optional defense-in-depth: allow `'` inside `_SINGLE_QUOTED_PATH_RE`'s lookahead when followed by a word character (`O'Connor`), while keeping `; ` (semicolon + space) rather than bare `;` as the unquoted list separator.
