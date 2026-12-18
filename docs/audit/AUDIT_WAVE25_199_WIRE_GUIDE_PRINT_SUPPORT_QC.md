# AUDIT — Wave 25 Slice 2 `#199 WIRE-GUIDE-PRINT-SUPPORT-QC` (V2-149 → Step 7 `GuideExportPanel`)

- **Audited SHA:** `4221f1e6` (`team/WAVE25-WIRE-GUIDE-SUPPORT`, audit worktree `AUDIT-WAVE25-199`)
- **Base `main` SHA:** `90d4245e` (merge-base = `90d4245e`, clean rebase)
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · gpro2 Claude pool (independent cross-vendor, Step 5)
- **Date:** 2026-12-19
- **Reference:** `wave25_c1_opus_review.md` (X-1..X-4, 199-1..199-5, Trim 3)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 1 | P3: 3**

Verification level: **synthetic only**. Analytic box/collar phantoms plus the mock `GuideExportPanel` harness. Nothing was run in real Slicer on `real_lower`/`real_upper`, and nothing has been clinically accepted.

---

## Findings

| ID | Sev | Location | Finding |
|---|---|---|---|
| F-1 | **P2 (blocks merge, outside the code diff)** | `outputs/agent_mailbox/to_claude/WAVE25-WIRE-GUIDE-SUPPORT_DONE.md` (missing); `guide_print_support_step.py:1305-1420` | **There is no real-bundle evidence for 199-2 and no DONE note.** `check_wp_gate.py --wp WAVE25-WIRE-GUIDE-SUPPORT --base 90d4245e` prints `FAIL … Missing DONE file`. The DONE note is in neither the audit worktree nor the implementer worktree. Package-only wiring is the conservative 199-2 branch and the Lead approved it. But nobody has measured, on the `real_lower`/`real_upper` guide bodies, the wall time and status of the full-body closed/manifold/Möller topology check that now runs on the package worker. That measurement is the Opus gate "Real-bundle evidence for 199-2", together with AGENTS §4 `REAL_CASES:`. The risk is package-export latency only: the QC is advisory and fails closed into `QC_UNAVAILABLE`, so it cannot block publish or fake a PASS. **Before merge:** produce the DONE note with `REAL_CASES:` (time and status on both bundles) and get `check_wp_gate` to `OK`. |
| F-2 | P3 | `guide_print_support_step.py:1267-1271` | `_select_intaglio_faces` silently relaxes to `dots > 0.0` when no face exceeds the preset `intaglio_normal_dot_min` (0.15). It still raises `EMPTY_INTAGLIO_FACES` when nothing faces the tissue side, and this is not a world-axis fallback. Still, it quietly overrides a preset assumption. Suggest disclosing this or failing closed in a later wave. |
| F-3 | P3 | `guide_print_support_step.py:1508-1524` | The formatter does not cap the size of `guide_horizontal_extents_mm` or `overhang_area_mm2` and does not run its final output through the guard. A forged diag with `1e300` prints a 300-digit number, which would trip `LONG_DIGIT_RUN_DETECTED` if someone re-guarded it. Engine output cannot reach this in practice (the inputs are real mesh extents in mm). Defence-in-depth only. |
| F-4 | P3 (pre-existing, informational) | `guide_export_panel.py:916` | The panel source contains the raw substring `"import re"` via `from ..logic import reg_step`. This was already in base (count = 1 at `90d4245e`) and this branch did not add it. The step file `guide_print_support_step.py` has zero `import re`/`re.compile`, so X-4 holds where it applies. |

No P0 and no P1 findings.

---

## Adversarial verification log

### 1. SHA & diff hygiene — PASS
- `git rev-parse --short HEAD` gives `4221f1e6`, and `git merge-base HEAD 90d4245e` gives `90d4245e`.
- `git diff --numstat 90d4245e..HEAD` touches exactly the 4 allowed files:
  - preset `+27`
  - `guide_print_support_step.py` `+893/-0` (append only)
  - `guide_export_panel.py` `+169/-4`
  - test `+937`
- `guide_print_support_step.py` lines 1–638 are **byte-identical** to the base: base has 638 lines, and `diff <(base|head -638) <(head|head -638)` matches. So `_storage_layout`, `_REVIEW_LAYOUTS` and `_VERIFY_PROVENANCE` are untouched.
- `git diff -- tests/contracts` is 0 lines.
- The step file has zero `import re`/`"import re"`/`re.compile`.
- `ast.parse(feature_version=(3,9))` passes on all 3 `.py` files.
- The 4 removed panel lines are exactly these, and nothing else:
  - 2 `_unpack_worker_result` calls, changed to `_unpack_all_worker_results`
  - 2 lines of the `submit(_run_package_with_qc …)` call, changed to `_run_package_with_all_qc`

### 2. Opus Step 2 overrides
- **199-1 — PASS.**
  - With `support_pins=()` the engine returns `FAIL`, with `UNSUPPORTED_PRINT_ISLAND` and `OVERHANG_SUPPORT_SPACING_EXCEEDED` (test `:336-357`).
  - The formatter prints the raw status at `:1495`, with no relabelling path, and adds `PRINT_SUPPORT_UNSUPPORTED_DISCLOSURE_VI` (exact string, `:725-727`) when `n_sup == 0`.
  - My probe also covered preview and export profiles: `FAIL` was kept and `"PASS" not in txt`.
  - Advisory-only holds by construction:
    - The worker `_compute_print_support_qc_worker` catches every `Exception` and returns `("QC_UNAVAILABLE", None)`.
    - `_apply_print_support_qc_outcome` is self-contained, with its own try/except.
    - `Package.publish` (`chairside_export.py:166-183`) never sees the QC and does not rebuild the body, so the QC'd body is the published STL.
  - Tests `:644` (FAIL publishes) and `:753` (corrupt preset → `QC_UNAVAILABLE`, publishes, canary not echoed) confirm this.
  - `grep support_pins|SupportPin` in the panel returns 0 hits, so there is no pins UI (Trim 3).
- **199-2 — PASS (code).**
  - Print QC runs only on `start_package` → `_run_package_with_all_qc` → `_finish_package`.
  - `_on_preview` and `_finish_preview` get a 2-tuple, so the print outcome is `None` and the panel shows `PRINT_SUPPORT_QC_SYNC_STATIC_NOTE`.
  - Sync export also shows that static note.
  - Test `:684-699` asserts 0 evaluator calls on preview.
  - The real-bundle timing evidence is still missing; see F-1.
- **199-3 — PASS.**
  - Class-level attrs exist: `print_support_qc_status = None`, `last_print_support_qc`, `last_print_support_diagnostics`, `print_support_qc_error`, `_print_support_qc_preset_path`.
  - Every runtime `print_support_qc_status.setText` (`:1192,1210,1228,1234`) is guarded by `is not None`. Line 337 is the constructor's `setTextFormat`.
  - In the AST, the first `def __init__` is at `:114` and contains `self.advanced.collapsed = True`.
  - Every `json.dumps` call has a literal `allow_nan=False` (AST scan found 0 violations).
  - The sleeve label is separate. `test_v2_195`'s last-`setText` assertions pass (30/30).
- **199-4 — PASS.**
  - `_run_preview_with_qc` and `_run_package_with_qc` are untouched (no `-` lines).
  - `_run_package_with_all_qc` delegates to `_run_package_with_qc`. Sleeve QC runs once per path (test `:692,719`, with total = 2 across preview and package).
  - `_unpack_all_worker_results` handles all three shapes (probe):
    - a 3-tuple returns `(r, s, p)`
    - a 2-tuple returns `(r, s, None)`
    - a bare result returns `('R', None, None)`
    - a malformed 3-tuple falls back to `_unpack_worker_result`; publish then fails closed and the package is discarded.
  - The worker passes `review_graph=None` (asserted on a non-main thread, `:721-722`).
  - On the UI thread the panel calls `_live_review_graph()`, which uses `type(graph) is _REVIEW_GRAPH_CLS` (`:1138-1141`).
  - The ReviewGraph `(version, state)` and `log` are unchanged after package (`:747-748`).
- **199-5 — PASS.**
  - `_derive_insertion_direction` (`:1233-1250`) has no world-axis default. Missing both sources raises `MISSING_INSERTION_DIRECTION` (test `:433-447`).
  - In my probe, a zero vector gives `ZERO_DIRECTION_VECTOR` and a NaN vector gives `NON_FINITE_VEC3_METADATA`; the worker maps both to `QC_UNAVAILABLE`.
  - The bore rule `:1371-1380` matches `guide_sleeve_qc_step.py:1647-1658` line for line:
    - stepped seat: `seat_d - bore_gap_mm`
    - plain bore: `inner_d`
  - The cross-test (`:393-426`) spies on `_EVAL_SLEEVE_QC` and gets 3.0 mm stepped and 1.6 mm plain, both equal to `0.5*outer_diameter_mm`.
  - The fallback `top = bottom − h·axis` is consistent with `guide_pipeline.py:550` (`up = −axis`).
  - No `setdefault`/`update`/`pop`/item assignment on `md` after line 638 (grep).
  - `metadata == deepcopy_before` is asserted on both the adapter and the panel paths (`:341,737`), and also in my probe.

### 3. Hardened preset loader & PHI/F06 — PASS
- The loader (`:678-1104`) has:
  - `parents[4]`
  - a lexical symlink/junction chain walk with the darwin `/var`, `/tmp`, `/etc` exemption
  - Windows reparse tags
  - `lstat` + `resolve(strict)` + `O_NOFOLLOW` + `fstat`
  - a bounded read of ≤ 65536 bytes
  - `_JSON_LOADS` with `parse_constant` and duplicate-key hooks
  - exact key sets: 11 top-level, 5 `assumptions`, 7 `_THR_FIELDS`
- My probe results:
  - `overhang=90` gives `OUT_OF_RANGE`, and `0` gives `NON_POSITIVE`
  - `tip=90` gives `OUT_OF_RANGE`, and `tip=0` is accepted (correct, since `0 ≤ tip < 90`)
  - `spacing=0` is rejected
  - an extra key is rejected
  - a `bool` value gives `INVALID_NUMERIC`
  - a duplicate key gives `DUPLICATE_JSON_KEY`
  - `NaN` gives `NON_FINITE_JSON_CONSTANT`
  - 70 kB of input gives `TOO_LARGE`
  - a disclaimer containing `/` or `cortical` gives `DISCLAIMER_POLICY_REJECTED`
- All errors are static and zero-echo.
- Vectors become exact `float` tuples via `_to_exact_vec3_tuple`. The SE(3) test feeds float32 numpy input over 3 random rigid poses and asserts `type(c) is float` (`:455-476`).
- **F06 sweep:** I ran each line of these through `validate_clean_identifier(ascii_only=False, max_len=1024)` with a `"/" not in` check, and all were clean:
  - the preset `disclaimer_vi`
  - `PRINT_SUPPORT_UNSUPPORTED_DISCLOSURE_VI`
  - `_UNKNOWN_PRINT_SUPPORT_QC_STATUS`
  - `PRINT_SUPPORT_QC_SYNC_STATIC_NOTE`
  - all 10 `_ALLOWED_REASONS`
  - formatted statuses for preview and export, the `n_sup > 0` branch, and the topology-invalid branch
- Forged reasons such as `"X/Y HU"` give `UNKNOWN`.

### 4. Runtime
Settings: `IMPLANTVN_DEMO_BUNDLE_DIR=…/implantvn/outputs/demo_bundles`, `IVN_EXTERNAL_SAMPLES_DIR=…/external_sample_data/blueskybio/cases`, `PYTHONPATH=<audit wt>:<audit wt>/slicer/ImplantVN`. The `ivn` and `ImplantVNLib` imports point at the audit worktree (verified).

| Command | Result |
|---|---|
| `pytest -o addopts="" -q tests/test_v2_199_wire_guide_print_support_qc.py tests/test_v2_149_guide_print_support_and_orientation_qc.py` | **48 passed** in 15.65 s |
| `pytest -o addopts="" -q tests/test_v2_195_wire_guide_sleeve_qc.py -k "not multi_sleeve and not voxel and not real_ and not guide_result and not preview_guide and not stepped and not plain_bore"` | **30 passed, 2 deselected** in 2.95 s |
| Inline adversarial probe (`scratch/probe199.py`: AST, F06, formatter variants, direction edge cases, unpacker, 12 preset mutations) | all as expected (see §1–3) |
| `check_wp_gate.py --wp WAVE25-WIRE-GUIDE-SUPPORT --base 90d4245e` | `FAIL: Missing DONE file`, see F-1 |

---

## Pass/fail reasoning
All five Opus overrides (199-1..199-5), Trim 3, and the cross-slice X-1/X-2/X-4 hold in code and tests:
- The FAIL is honest and never relabelled.
- Print QC is strictly advisory and never gates publish.
- Wiring is package-only, and sleeve QC runs once.
- The ReviewGraph is read-only, with the worker passing `None`.
- There is no world-axis fallback, the bore radius matches sleeve QC exactly, and `md` is not mutated.
- The preset loader is hardened and zero-echo.
- The F06 and `/` checks are clean.

Base lines 1–638 are byte-identical, `tests/contracts/` is untouched, and the target suites are green. No P0 or P1 findings, so the verdict is **PASS**.

F-1 is a process and evidence gap, not a code defect. Under AGENTS §3.4/§4, the Lead **must not merge** until the DONE note (with `REAL_CASES:` on `real_lower` and `real_upper`, including the 199-2 topology-check wall time and status) exists and `check_wp_gate.py` reports `OK`.
