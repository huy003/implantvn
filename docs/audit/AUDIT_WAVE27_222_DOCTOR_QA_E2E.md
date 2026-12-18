# AUDIT — Wave 27 #222 DOCTOR-QA-E2E-AND-CARBON-VISION (Step 5, independent cross-ecosystem)

- **Audited SHA:** `a0ce326f` (branch `team/WAVE27-DOCTOR-QA`, audit worktree `AUDIT-WAVE27-222`)
- **Base `main`:** `b60a7e90`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (other session, other vendor)
- **Date:** 2026-12-19
- **Reference:** Step 2 Opus review `doctor_qa_opus_review.md` (DQA-01..DQA-11, T1..T7, Layer 2 verbatim)
- **Audit mode:** code, static checks, dry-run and adversarial probes only. **No live Slicer GUI was launched**: Huy has not yet approved opening a visible window. No repo source was edited and nothing was committed.

## VERDICT: PASS (code/logic/tests/safety scope)

**Severity tally: `P0: 0 | P1: 0 | P2: 2 | P3: 5`**

> **Pre-live-run note (blocks DoD #9, not this code PASS):** The required live acceptance has **not** been run. That means one real macOS Slicer 5.8.1 GUI run on `real_lower` + `real_upper`, with `verification_tier=slicer_gui_real_samples_*`, every `vtk_viewport_nonblack == true`, and `git status` clean afterwards, labelled "macOS Slicer GUI run, not Windows, not clinical". It must be run once Huy approves opening a visible Slicer window. DoD #9 stays unchecked until then. Under CLAUDE.md, a Qt-mock or dry-run alone is not acceptance for a UI/Slicer WP. P2-2 below (missing `222_DONE.md`) must also be fixed before merge.

## 1. Exact SHA and diff hygiene

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `a0ce326f` ✅ |
| `git diff --stat b60a7e90..HEAD` | 4 files: `.gitignore` (+1 `outputs/doctor_qa/`), `docs/qa/DOCTOR_QA_RUBRIC.md` (+129), `scripts/doctor_qa_e2e.py` (+2328), `tests/test_v2_222_doctor_qa_e2e.py` (+491) ✅ |
| Edits to `ivn/`, `slicer/`, `config/`, `tests/contracts/` | **0** ✅ |
| Py3.9 AST (`feature_version=(3,9)`) on both .py files | OK ✅ |
| `check_portability.py` (script + test) | `0 portability violations` ✅ |
| `check_windows_readiness.py --strict` (script + test) | `2 files, 0 findings (strict)` ✅ |
| `git status` after all my runs | clean (only pre-existing ignored `__pycache__`/`.pytest_cache`) ✅ |
| `check_wp_gate.py --wp 222` | **FAIL: missing `outputs/agent_mailbox/to_claude/222_DONE.md`** → P2-2 |

## 2. Step 2 override verification (DQA-01..DQA-11, T1..T7)

| ID | Verdict | Evidence (`scripts/doctor_qa_e2e.py` unless noted) |
|---|---|---|
| DQA-01 | ✅ | No `cw.split` (grep 0). `split = self.cw.shell.root_widget.parentWidget()` at :2073. `WA_ShowWithoutActivating` at :2071 and `resize(1440, 900)` at :2072, both **before** `cw.start(SimpleNamespace(mode="demo", case=None, headless_smoke=True))` at :2077. The bootstrap at :2146-2168 copies `launch_implantvn_chairside.py:main()`: the `slicer.modules.implantvn.path` check, the `sys.path[:0]` insert, the `ivn.__file__` check, `IMPLANTVN_NO_AUTOLOAD`, `bundle_root`→`BUNDLE_ENV`, invalid-bundle reject, and the manifest check. `cw.start` itself (launcher :92-117) calls `show()` and runs the built-in init assertions. |
| DQA-02 | ✅ | `slicer_demo_capture` grep 0. Local `_local_geometry(cw)` at :1001 uses `cw.window`/`cw.manager`. The only `mainWindow`/`QEventLoop`/`exec_` hits are in comments (:986, :1002). `_pump`/`_wait_until` use `time.sleep(0.04)` + `slicer.app.processEvents()` (:985-998). |
| DQA-03 | ✅ | The `real_upper` sinus block (:1543-1572) runs after `_drag_pose` (:1516) and `_confirm_l8_seed` (:1526). It uses `_mark(sinus,"site",…)` and `_mark(sinus,"seed",…,_air_seeds(vol,pose,preset)[0])`, with no bare `.click()` for placement. |
| DQA-04 | ✅ | Mandible: `not _window_box.enabled` **or** `"NON_MAXILLA_OR_AXIS" in status` (:1495-1498). Maxilla: `rbh_status != "PASS"` and `rbh_lower_bound_after_budget_mm is None` (:1553-1557). `editor.current_pose.catalog_ref` (:1529). Persona B uses `shell._status_label.text.startswith("BLOCKED:")` (:1836-1840); chrome `export_pdf` does set the `"BLOCKED: …"` prefix (`studio_chrome.py:1784`). Steps 2/8 are never hard-asserted: Persona A clicks only 3-7 and 9, and the storm iterates `shell.DEMO_STEPS`. Statuses are recorded as observed, with no pre-filled PASS (see P3-2 for a nuance). |
| DQA-05 | ✅ | `AA_DontUseNativeDialogs=True` is the first statement in `run()` (:2067), before any widget. `_redirect_temp_providers` (:1362-1378) sets `pdf_output_dir`, `guide_export_panel.output_dir_provider`, `guide_window_panel.output_dir_provider`, `clinic_case_provider`, `IVN_CLINIC_CASE_DIR` and `IVN_SEG_HOME` before the first click (:2080). The host child env also sets both env vars (:694-695). `Ctrl+S` grep 0. The watchdog `QTimer` keeps a strong ref in `self._watchdog_timer` (:1178, :2083). |
| DQA-06 | ✅ | Live dry-run output: `verification_tier="dry_run_headless"`, `overall_passed=None`, all `personas.*.passed="not_run"`, `qc_panels_exercised=[]`, `screenshots=[]`. `ShellSession` appears only in a comment (:874). There is no persona simulation. |
| DQA-07 | ✅ | `atomic_write_json` (mkstemp + fsync + `os.replace`, :145-165). `_flush_telemetry(status="partial")` runs after each case (:2110) and after Persona B (:2115). Default `--total-timeout 2400` (:43). On `TimeoutExpired` the host sets `status="timed_out"`, downgrades the tier to `slicer_gui_degraded_capture`, sets `overall_passed=False`, and still writes `vision_review_prompt.md` (:2236-2308). This was verified by probe. |
| DQA-08 | ✅ | No `vtkWindowToImageFilter`/`QPainter` (grep 0). `_force_render_all_views` → `forceRender()` runs before `window.grab()` (:1320-1321). The per-view luminance stddev check (`VIEWPORT_NONBLACK_STDDEV_MIN=2.0`, :1081-1110) → `slicer_gui_degraded_capture` (:1381, :797-813) → rubric `DEGRADED_CAPTURE` = P0 (`DOCTOR_QA_RUBRIC.md:23-24,57,62`). The runbook covers awake/unlocked and no-focus-steal (`RUBRIC.md:116-117`). |
| DQA-09 | ✅ | `reject_quantitative_density` is wrapped in try/except, and a raise counts as F06 (:480-484). This matches the raising semantics at `ivn/bone_quality.py:1210`. The auditor imports only `ivn.phi_f06_guard` + `ivn.bone_quality`, with no `ImplantVNLib.ui`. If the loader fails it fails closed to `auditor_unavailable` (:421-451). `display_rel_path` gives repo-relative output only (see P3-3). Child stdout samples go through `auditor.sanitize_text` (:777-782). |
| DQA-10 | ✅ | Persona B re-checks state after `set_workflow_mode("audit")`: if `demo_bundle is None` it calls `shell.open_case(key)`, and it asserts `demo_mode is False` with a matching case key (:1815-1824). Persona B checks for an empty export dir recursively with `pb_dir.rglob("*")` (:1877). `finally: _redirect_temp_providers` runs before Persona C (:1898-1900). |
| DQA-11 | ✅ | `--promote-doc` → rc=2 (verified). The allowlist is `launcher.CASES` = `('real_lower','real_upper')`. `r46,r16` are accepted only with `--phantom` (verified rc=2 without, rc=0 with), and the tier gets the `_phantom` suffix (:632). Persona B and C run on `real_lower` (:2113). The cap is 14+1 (verified). The verbatim tier and ReviewGraph lines appear in both the rubric (:3,5,73-74) and the generated prompt. `DEGRADED_CAPTURE`/`NOT_SCORABLE_DRY_RUN` gates are present. `csa run` appears only as a commented example (:862-867, `RUBRIC.md:127`). The static gates run as `[sys.executable, script, target]` + `PYTHONUTF8=1` (test :450-470). |
| T1-T7 | ✅ | T1 (no composite) and T2 (no ShellSession) were confirmed above. T3: the storm is one Basic↔Full cycle, one reverse DEMO_STEPS pass and one Ortho round-trip, with no Ctrl+1/2/3 repeats (:2015-2033). T4: bridge, hollowing and multi run on `real_lower` only. T5: 14+1 cap and default `--max-width 1440`. T7: 7 tests cover the required matrix. |

I also checked API surface for all ~190 UI/logic attribute and function names the in-Slicer runner uses, with a static grep over `slicer/ImplantVN`, `scripts` and `ivn`. All of them resolve. That includes `real_seed_panel.diameter/length/platform/axis/button` (`real_seed_panel.py:37-49`), `sinus_panel._window_*`, `guide_export_panel._preview_future/_suggestion_job/start_package`, `chrome.dispatch_shortcut/export_pdf` and `ChairsideWindow.start/shutdown`.

## 3. Findings

### P2-1: Persona B cannot see XNav writes, which go to the real `$HOME`
- **Where:** `scripts/doctor_qa_e2e.py:1846` calls `shell._on_export_xnav()` directly. `:1877-1889` scans **only** `pb_dir` to derive `xnav_files_written` and `step9_pdf_and_xnav_blocked`.
- **Why:** `_on_export_xnav` hard-codes `dest = Path.home() / "ImplantVN_demo_reports"` (`slicer/.../ui/main_shell.py:1307`). It has no provider, so the harness cannot redirect it without touching `ui/`, which is out of scope. Today the export is gated by `_require_export` (`real_plan.py:594`), so it fails closed in practice. But if that gate regresses, the harness itself would write RESEARCH XNav files into the clinician's real HOME and still report `xnav_files_written: 0` / `step9_pdf_and_xnav_blocked: true`. That is a false negative on the very property Persona B exists to detect, and it breaks the DQA-05 intent of no writes outside the temp dir.
- **Fix (recommended before the first live run):** snapshot a recursive file list (count and mtime only, no names echoed) of `Path.home()/ImplantVN_demo_reports` before and after Persona B, and add new files to `xnav_files_written`. Alternatively, drop the direct `_on_export_xnav()` call and assert only the status text. A follow-up WP could add an `xnav_output_dir` provider in `main_shell`.

### P2-2: WP gate FAIL: `222_DONE.md` missing (process, merge-blocking)
- `python scripts/check_wp_gate.py --wp 222` → `Missing DONE file: outputs/agent_mailbox/to_claude/222_DONE.md`. Under CLAUDE.md the Lead must reject merge while the gate fails. The DONE file should carry the live macOS GUI run evidence: tier, per-view nonblack result, timings, and `git status` clean.

### P3-1: `step7_blocked` treats any exception as "blocked"
- `:1854-1858` has `except (WorkflowGateError, Exception)`, which counts a harness/AttributeError as a pass of the block assertion. The independent `zero_artifacts` check (provider = `pb_dir`) mitigates this. Narrow it to `(WorkflowGateError, GuidePipelineError)` and record the exception type.

### P3-2: `_record_qc` status token is a substring heuristic
- `:1211-1215` checks `PASS` first, so `"BYPASS"` or `"PASS/FAIL…"` would be tagged PASS. `:1499` falls back to `"BLOCKED"` when the status text is empty (the mandible silent-return path). This is observational only and does not feed `overall_passed`. Prefer token-boundary matching and record `"EMPTY"` instead of inferring `BLOCKED`.

### P3-3: `display_rel_path` fabricates a path for `--out` outside the repo
- `:140-142`: an external `--out` is rendered as `outputs/doctor_qa/<leaf>`, which does not exist, so the Layer 2 reviewer is pointed at the wrong location. Either restrict `--out` to under `outputs/doctor_qa/` or render it as `<external>/<leaf>`. There is no privacy leak; this is only accuracy.

### P3-4: The error path can skip the final `status="error"` flush
- `:2124-2125`: if the emergency `_capture` raises (for example `grab()` fails), `_flush_telemetry(status="error")` is skipped. The host still turns `partial` plus rc≠0 into `error`/`overall_passed=False` (:803-817), so this fails closed. Wrap the emergency capture in try/except.

### P3-5: A uniform-colour viewport counts as degraded
- `_qimage_rect_stddev` < 2.0 (:52, :1108) flags any flat viewport, such as an empty uniform background, as black. This fails closed (false `DEGRADED_CAPTURE`, never a false pass). Watch for it on the first live run and tune only with evidence.

## 4. Adversarial verification log

| Probe | Result |
|---|---|
| `pytest -o addopts="" -q tests/test_v2_222_doctor_qa_e2e.py` (repo `.venv`) | **7 passed** in 1.86 s |
| `--dry-run --out /tmp/…/run1` (.venv, UTF-8) | rc=0, `DRY_RUN_OK out=outputs/doctor_qa/run1`. Tier `dry_run_headless`, overall `None`, personas `not_run`, `[]`/`[]`, auditor passed 6/6 |
| `--dry-run` under `PythonSlicer` (`~/Applications/Slicer.app/.../PythonSlicer`) | rc=0. After `import doctor_qa_e2e` + building the auditor, `'qt' in sys.modules == False` and `'slicer' in sys.modules == False`, auditor available |
| Host path / `$HOME` echo in `telemetry.json` + prompt (`/Users`, `/tmp`, `/private`, `$HOME`) | 0 hits |
| `builtins.__import__` blocking `qt`/`slicer`/`vtk`/`ctk` (python `-I`) | Auditor imports and runs: `available=True` |
| 18 malicious strings: VN/DICOM PHI (`Họ tên:`, `PatientName=NGUYEN^VAN^AN`, `(0010,0010)`, SĐT/CCCD/email/birthdate), F06 (`850 HU`, `HU: 1200`, `Misch D2`, `Lekholm & Zarb`, `xương loại D3`, `Hounsfield 700`), paths (POSIX, `C:\Users\…`, `~/…`, `file://`) | **0 leaks**. Every string scrubbed to `<PHI đã ẩn>`/`<F06 đã ẩn>`/`<path>`/`<REDACTED:…>` |
| 8 benign UI strings (GV UNVERIFIED label, `Ø 4.1 × 10 mm`, `2.0 mm` clearance, `BLOCKED: …`, mode label) | 0 false positives, `passed=True` |
| Widget-name injection `../../etc` | sanitized to `.._.._etc` |
| `guard_loader=lambda: None` | `<REDACTED:auditor_unavailable>`, `passed=False` (fail-closed) |
| Invalid cases: `r46` without `--phantom`, `real_lower,../x`, empty, `--promote-doc`, `--max-width 5000`, `--total-timeout 0` | all rc=2 (`SafeParser`, no echo of input) |
| PNG IHDR: valid 2880×1800 → downscale (1440, 900); empty, GIF and truncated input | parsed; all 3 rejected with `ValueError` |
| Viewport stddev: all-black / flat grey / noise | 0.0 / 0.0 / 74.0 → black and flat flagged, noise passes |
| Screenshot registry: 20 regular + 2 emergency attempts | 14 regular kept, emergency index 15, second emergency rejected; width > cap raises |
| Timeout reconcile with traceback + PHI + path + HU in child stdout | `status=timed_out`, tier `slicer_gui_degraded_capture`, `overall_passed=False`, `traceback_count=1`, samples sanitized; `json.dumps(allow_nan=False)` OK; prompt has both verbatim lines + `DEGRADED_CAPTURE` + `NOT_SCORABLE_DRY_RUN` gates |
| `evaluate_overall_passed`: one non-black=False shot / clean / Persona B `pdf_files_written=1` | False / True / False |

## 5. Pass/fail reasoning

- **Correct and safe:** the honesty and fail-closed properties the Step 2 review required hold. The dry-run cannot claim a GUI pass. Degraded, partial and timed-out runs cannot reach `overall_passed=True`. The PHI/F06 auditor is qt/slicer-free, zero-echo against adversarial input, and fails closed when unavailable. Every output provider the harness can reach is redirected into a temp dir before the first click. The Layer 2 prompt carries the verbatim tier and ReviewGraph disclaimers.
- **Repo footprint:** exactly the 4 allowed files. The static gates are clean.
- **No P0/P1:** the two P2s are a detection gap in Persona B's XNav check (no false pass unless the product gate regresses) and a missing process artifact. The five P3s are robustness and accuracy nits, and every one of them fails closed.
- **Still open, not covered by this PASS:** the live macOS Slicer 5.8.1 GUI acceptance run (DoD #9) after Huy's approval, `222_DONE.md` so the WP gate passes (P2-2), and, recommended before that live run, the P2-1 HOME snapshot fix.
