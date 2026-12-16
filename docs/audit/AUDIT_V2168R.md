# Adversarial Core P0 Re-Audit — `V2-168-P0-PLANNER-CATALOG` (R2)

- **VERDICT: PASS**
- **Auditor:** Independent Opposite-Model Adversarial Core P0 Re-Auditor (`Neon Extra` on `gultra2`)
- **Branch / Worktree:** `team/AUDIT-V2168` (`/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2168`)
- **Audited Commit SHA: 9eddd781** (`Carbon High` — `V2-168 R2`)
- **Main Base SHA: 9bbd2f86**
- **Finding Counts: P0: 0 | P1: 0 | P2: 2 | P3: 1**
- **Verification Level:**
  - **Independent Re-Auditor (this report):** Synthetic & adversarial deterministic Python probes + targeted `pytest` (`183 passed, 1 skipped` in sandboxed Python `3.14` with in-memory `pydicom` stub), static portability (`0` violations), Windows readiness (`0` findings), and Python 3.9 AST parse (`6/6` OK).
  - **Lead Verification at `9eddd781` (cited from `V2-168-P0-PLANNER-CATALOG_DONE.md`):** `.venv` Python `3.14.6` (`603 passed, 0 failed`) + headless `PythonSlicer 3.9.10` (`213 passed, 0 failed`, including live `real_lower` `0.2 mm` and `real_upper` `0.35 mm` collar-rim collision + body-only clear controls).
  - **Not yet clinically validated:** No workstation clinical sign-off by a clinician yet.

---

## Executive Summary

`V2-168 R2` (`9eddd781`) **closes all 13 findings (`2 P0 · 4 P1 · 3 P2 · 4 P3`)** from `docs/audit/AUDIT_V2168.md` with **zero P0 and zero P1 regressions** under ruthless adversarial stress testing:

1. **`AUDIT-P0-01` & `AUDIT-P1-01` CLOSED (`ivn/planner.py:1777-2089`):** Dedicated fallback-proof `_eval_collar_frustum_clearance` replaces the narrow `c_imp` fallback. Replaying the `0.2 mm` `160³` CBCT collar-rim hit (`x_rim=19.95` vs `[19.90, 20.10]`) now reports `clearance_canal_mm=0.0, collision_canal=True` (rejected by `ivn.decision.decide`); `x=20.2` reports `0.0, False`; `x=21.0` reports `0.583, False`. Exact `0.0` mm discrepancy was verified across all 3 EDT branches (`_sub_edt`, `_lazy_edt`, direct `_edt_distances_at_points`) against brute-force full-volume SciPy EDT on isotropic, oblique `SE(3) 1000 mm`, and anisotropic `(0.2, 0.2, 1.0)` volumes. Flared collar slant-length stepping (`n_z = max(2, ceil(slant_len/step_mm)+1)`) and exact K7 sampling bound `max(0.5*hypot(slant_step, max_arc), 0.5*hypot(top_rad_step, max_arc))` catch the `0.1 mm` flared collar repro (`D=2, P=10, hc=0.5`, `perp_dist=0.0062 mm` -> `0.0, True`) and passed **96/96** randomized oblique `SE(3) 1000 mm` anisotropic K7 lower-bound probes (`step_mm in {0.1, 0.5}`, `hc in {2.0, 0.5, 0.15, 0.05}`) with **0 violations**.
2. **`AUDIT-P0-02` CLOSED (`ivn/planner.py:2092-2209, 2850-2885`):** Forwards `platform_diameter_mm`/`collar_height_mm` when `measure_safety` supports them and runs `_augment_safety_metrics_for_wider_collar` otherwise (with zero edits to `ivn/safety_link.py`). Exact replay (`CanalPath` at `(13.0, y, 5.5)` + neighbor at `x=15.0`) reports `collision_canal_path=True`, `clearance_canal_path_mm=-1.209`, `clearance_canal_min_effective_mm=-1.209`, `pair_overlap=True`, `pair_min_surface_distance_mm=0.0`, `pair_violation_count=2` (rejected by `decide`). Multi-neighbor (4-neighbor hit+angle / angle-only / collar-too-close / clear combinations), tilted candidates, oblique neighbors, `undirected_axes=True`, `SE(3) 1000 mm` invariance (`< 1e-12`), wider-apex + wider-collar (`Ø3/Ø6/Ø5`), duck-typed review-supplied collar, mask-OOB fail-closed (`None`), tiny collar/body `< SIZE_MIN_MM` fail-closed (`None`), combined mask+path+drill+`error_budget_mm=0.5`, and `plan_default` VNS refinement all passed with exact violation counts and zero double-counting.
3. **`AUDIT-P1-02`, `AUDIT-P1-03`, `AUDIT-P1-04` CLOSED (`ivn/catalog.py`, `ivn/planner.py`):**
   - `ReviewedImplant.__post_init__` (`ivn/catalog.py:442-448`) and `_resolve_reviewed_catalog_items` (`ivn/planner.py:1211-1321`) reject all `bool`/`np.bool_`/str/complex/`NaN`/`Inf`/`<=0`/`10**400`/missing `collar_height_mm`/float64 degeneracy vectors while preserving valid wider apex (`Ø3 -> Ø6`).
   - Recursive `_scan_nested_units` (`ivn/catalog.py:1050-1083`) blocks `components[0].lip.units="cm"` (and `None`/`"MM"`/`"mm "`/`True`/`1`/`["mm"]`), deeply nested dicts/lists, kit root, combined `drill_kit`, and `_custom.units="cm"` while keeping valid `lip.units="mm"` `READY_FOR_L6` and official templates `PLACEHOLDER_ONLY`.
   - `scan_catalog_phi` and `scan_placeholder_markers` (`ivn/catalog.py:746-766, 819-831`) block `0010,0010=QA`, `[0010,0010]=QA`, `0010, 0010=QA`, `D.O.B.=1990`, `D.O.B.: 1990`, `M.R.N.=9911`, `B.N.=01`, `S.D.T.=0912`, `C.C.C.D.=123`, `S.S.N.=123`, fullwidth NFKC, zero-width `\u200b`, and `Me`/`Mc` (`\u20dd`, `\u0903`) marks across paths/phones/emails/placeholders with **zero echo** and **zero Vietnamese false positives** (`"Hàm dưới: răng 46"` clean).
4. **All prior `P2-01..03` & `P3-01..04` CLOSED.** Extended red-teaming surfaced only **2 non-blocking P2** hardening opportunities (pre-existing `Mn` diacritic smuggling in path/phone/placeholder checks and unspaced `{` / `:` left boundaries on patient markers) and **1 P3** defense-in-depth item (`_scan_nested_units` depth > 40 in standalone `load_catalog`).

---

## Gate & Regression Suite Verification

| Check | Command / Scope | Result |
|---|---|---|
| Targeted Pytest (4 suites, in-memory `pydicom` stub, Python `3.14`) | `tests/test_v2_168_astra_p0_planner_catalog_hotfix.py`, `tests/test_v2_125_planner_p0_apex_drill_safety_astra_hotfix.py`, `tests/test_v2_139_catalog_l6_and_select_p0_astra_hotfix.py`, `tests/test_catalog.py` | **183 passed, 1 skipped** (`3.24s`; skipped test requires external demo bundle verified by Lead in `PythonSlicer 3.9.10`) |
| Static Portability | `python3 scripts/check_portability.py ivn slicer scripts` | **PASS** (`0 portability violations found`) |
| Windows Readiness | `python3 scripts/check_windows_readiness.py ivn slicer scripts` | **PASS** (`276 files, 0 findings (advisory)`) |
| Python 3.9 AST Parse | `ast.parse(..., feature_version=(3, 9))` on `ivn/planner.py`, `ivn/catalog.py`, `ivn/catalog_select.py`, `ivn/plan_default.py`, `tests/test_v2_125_...py`, `tests/test_v2_168_...py` | **PASS** (`6/6 PY39 AST OK`) |

---

## Prior `AUDIT_V2168.md` Closure Matrix (13/13 Closed)

| Prior ID | Severity | Status at `9eddd781` | Verification Evidence |
|---|---|---|---|
| `AUDIT-P0-01` | P0 | **CLOSED** | `0.2 mm` `160³` rim hit `19.95` -> `(0.0, True)`, rejected; `20.2` -> `(0.0, False)`; `21.0` -> `(0.583, False)`; `0.0` mm diff across `_sub_edt`, `_lazy_edt`, `_edt_distances_at_points` vs full-volume SciPy EDT; `SE(3) 1000 mm` collar FOV breach (`3.9995` -> `None`, `4.01` -> valid) invariant across `0°/90°/oblique`. |
| `AUDIT-P0-02` | P0 | **CLOSED** | Exact `CanalPath` `(13.0, y, 5.5)` + neighbor `x=15.0` -> `(-1.209, True)`, `(0.0, True, viol=2)`, rejected; 4-neighbor combos exact (`3, 1, 1, 0, all=5, sub=2`); tilted + oblique + `SE(3) 1000 mm` `< 1e-12`; `undirected_axes=True`, wider apex+collar (`Ø3/Ø6/Ø5`), review-supplied collar, mask-OOB `None`, tiny collar/body `None`, `plan_default` VNS guard all PASS. |
| `AUDIT-P1-01` | P1 | **CLOSED** | `0.1 mm` flared collar (`D=2, P=10, hc=0.5`, `perp_dist=0.0062 mm`) -> `(0.0, True)`; **96/96** randomized oblique `SE(3) 1000 mm` anisotropic `(0.2,0.2,1.0)`/`(1.0,0.2,0.2)`/`(0.15,0.3,0.75)` cases at `step_mm in {0.1, 0.5}` had **0 K7 violations**. |
| `AUDIT-P1-02` | P1 | **CLOSED** | `ReviewedImplant.__post_init__` (`ivn/catalog.py:442-448`) & `_resolve_reviewed_catalog_items` (`ivn/planner.py:1211-1321`) reject all `bool`/`np.bool_`/str/complex/`NaN`/`Inf`/`<=0`/`10**400`/missing collar/float64-collapse cases; valid wider apex `ReviewedImplant("r", 3.0, 6.0, 10.0)` preserved. |
| `AUDIT-P1-03` | P1 | **CLOSED** | `_scan_nested_units` (`ivn/catalog.py:1050-1083`) blocks `lip.units` (`"cm"`, `None`, `"MM"`, `"mm "`, `True`, `1`, `["mm"]`), deep lists/dicts, kit root, combined `drill_kit`, `_custom.units="cm"` across both `validate_commercial_catalog_bundle` and `load_catalog`; `lip.units="mm"` unlocks `READY_FOR_L6`; template stays `PLACEHOLDER_ONLY`. |
| `AUDIT-P1-04` | P1 | **CLOSED** | `0010,0010=QA`, `[0010,0010]=QA`, `0010, 0010=QA`, `D.O.B.=1990`, `D.O.B.: 1990`, `M.R.N.=9911`, `B.N.=01`, `S.D.T.=0912`, `C.C.C.D.=123`, `S.S.N.=123`, fullwidth NFKC, `\u200b`, `\u20dd` (`Me`), `\u0903` (`Mc`) in paths/phones/emails/placeholders all blocked with zero echo; 7 clean Vietnamese/technical controls (incl. `"Hàm dưới: răng 46"`) produce `[]`. |
| `AUDIT-P2-01` | P2 | **CLOSED** | `_cylinder_fov_gap_mm` / `_cylinder_in_fov_analytic` (`ivn/planner.py:1534-1565`) return `-inf` / `False` on `bool`/`np.bool_`/str/complex/`10**400`/NaN/Inf/`<=0` in radius and coordinates. |
| `AUDIT-P2-02` | P2 | **CLOSED** | `_TruncatedSinusMask` on `41³` AND `0.2 mm` `160³` fallback preserves witnessed body interior hit `(0.0, -0.5, True)`, collar rim order-0 hit `(0.0, -0.5, True)`, and collar interior hit `(0.0, -0.5, True)`, while returning `(None, None, None)` when neither collides. |
| `AUDIT-P2-03` | P2 | **CLOSED** | `CatalogItem(10**400)` -> `CatalogError`; `plan_default(planned_size=(10**400, 10.0))` -> `PlanningPresetError`; `Volume(provenance=MappingProxyType({"frame": ["RAS"]}))` -> `PlannerError`. |
| `AUDIT-P3-01` | P3 | **CLOSED** | 4-way exact parity verified across `CatalogItem`, `validate_commercial_catalog_bundle`, `planner._extract_catalog_items`, `_resolve_reviewed_catalog_items`, and `ParametricImplantSpec.from_entry` on `platform=4.0+1e-10` (`collar=0`), `dome=1e-20`, `collar=10-1e-16`, `collar=5 + dome=5-1e-16`. |
| `AUDIT-P3-02` | P3 | **CLOSED** | `_cylinder_fov_gap_mm` docstring (`ivn/planner.py:1529-1531`) updated to `r * ||g_m x u||`. |
| `AUDIT-P3-03` | P3 | **CLOSED** | `_site_clearances` (`ivn/planner.py:3015-3017`) delegates directly to `_cylinder_fov_gap_mm`. |
| `AUDIT-P3-04` | P3 | **CLOSED** | `planned_size_for_fdi` (`ivn/plan_default.py:191`) validates via `_validate_planned_size_pair` (rejects `bool`/`np.bool_`/str/`10**400`/`NaN`/`<=0`/missing). |

---

## Remaining Non-Blocking Findings (Hardening Follow-Ups)

### P0 Findings
None (`0`).

### P1 Findings
None (`0`).

### P2 Findings (Moderate — Non-Blocking Pre-Existing Red-Team Hardening)

#### `AUDIT-R2-P2-01` — `Mn` Combining Accent Obfuscation in Paths, Phones, and Placeholders Bypasses Single-Pass `cleaned` Scan

- **Severity:** `P2` (non-blocking adversarial Unicode obfuscation; pre-existing in `V2-81`/`V2-139` — all `Me`/`Mc`/`Cf` vectors and `Mn` in patient markers/DICOM tags/emails are caught).
- **Locations:**
  - `ivn/catalog.py:870-906` (`_phi_code_for_text` runs `_PHI_USER_PATH_RE`, `_PHI_EMAIL_RE`, `_PHI_PHONE_*`, and `_PHI_ID_*` only against `cleaned = _normalize_phi_text(text)`, not `folded = _fold_phi_text(text)`)
  - `ivn/catalog.py:1004-1006` (`_contains_placeholder_token` checks only `_normalize_phi_text(text).casefold()`, not `_fold_phi_text(text).casefold()`)
- **Deterministic Repro:**
  ```python
  from ivn.catalog import scan_catalog_phi, scan_placeholder_markers
  assert scan_catalog_phi({"source_note": "/U\u0301sers/alice/case"}) == []
  assert scan_catalog_phi({"source_note": "09\u030112345678"}) == []
  assert scan_placeholder_markers({"source_note": "SYN\u0301THETIC"}) == []
  ```
- **Recommendation (follow-up):** Run path/email/phone/ID regexes against both `cleaned` and `folded` in `_phi_code_for_text`, and check `_fold_phi_text(text).casefold()` in `_contains_placeholder_token` (preserves zero Vietnamese false positives because folded Vietnamese technical text contains no user paths, phones, emails, or placeholder tokens).

#### `AUDIT-R2-P2-02` — Unspaced `{` or `:` Immediately Before Patient Markers Bypasses `_PHI_PATIENT_MARKER_RE`

- **Severity:** `P2` (non-blocking; pre-existing left-boundary class in `_PHI_PATIENT_MARKER_RE`; spaced `"note: D.O.B.=1990"` and JSON object keys `{"D.O.B.": "1990"}` are caught).
- **Location:** `ivn/catalog.py:747` (`r"(?:^|[\s;,|(\[\"'/])(?:"` omits `{` and `:`).
- **Deterministic Repro:**
  ```python
  from ivn.catalog import scan_catalog_phi
  assert scan_catalog_phi({"source_note": "{D.O.B.=1990}"}) == []
  assert scan_catalog_phi({"source_note": "note:D.O.B.=1990"}) == []
  assert scan_catalog_phi({"source_note": "note:PatientName=QA"}) == []
  ```
- **Recommendation (follow-up):** Extend the left-delimiter class at `ivn/catalog.py:747` to `[\s;,|(\[{\"'/:]`.

### P3 Findings (Low — Defense-in-Depth)

#### `AUDIT-R2-P3-01` — `_scan_nested_units` Silently Stops at `depth > _MAX_SCAN_DEPTH` (`40`) Without Failing Closed for Standalone `load_catalog`

- **Severity:** `P3` (`validate_commercial_catalog_bundle` already fails closed with `MAX_DEPTH_EXCEEDED` via `scan_catalog_phi`, and `load_catalog` only consumes depth-2 `items[*]`, ignoring deep metadata).
- **Location:** `ivn/catalog.py:1061-1062` (`if depth > _MAX_SCAN_DEPTH: return`).
- **Repro:** A catalog JSON with `cat["extra_deep"]` nested 45 dicts deep containing `{"units": "cm"}` at leaf depth 45 is rejected by `validate_commercial_catalog_bundle` (`INVALID_DATA`, `MAX_DEPTH_EXCEEDED`) but silently accepted by `load_catalog`.
- **Recommendation (follow-up):** Append a `MAX_DEPTH_EXCEEDED` finding when `depth > _MAX_SCAN_DEPTH` in `_scan_nested_units` (mirroring `scan_catalog_phi` at `ivn/catalog.py:961-962`).

---

## Final Verdict

**VERDICT: PASS** (`P0: 0 | P1: 0 | P2: 2 | P3: 1`). All 13 findings from `docs/audit/AUDIT_V2168.md` (including both clinical-safety P0s and all 4 P1s) are verified closed at `9eddd781` with zero code regressions and clean portability/Windows/Python 3.9 AST gates. Safe for Lead to commit `AUDIT_V2168R.md` and proceed with merge; the 2 P2 / 1 P3 hardening items may be queued as a small follow-up cleanup.
