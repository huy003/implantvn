# Unified Cluster D Audit: S3-CAT-1 + S3-CAT-3 (DoD #8 Catalog Provenance, Drill Alignment, Multi-Vendor T24)

- **Auditor:** Claude Opus 5.5 High (`max5x`), independent cross-ecosystem Step 5. Read-only on source and tests.
- **R2 audited SHA:** `71e89678` (delta `3a3e1d74..71e89678`, P1-1 fix). **R1 audited SHA:** `3a3e1d740e67012968c32c2299a55128514d39b3`.
- **Commits:** `07383077`, `0a8c87c0` (S3-CAT-1); `a241cccb`, `3a3e1d74`, `71e89678` (S3-CAT-3).
- **Rulings checked:** Opus Step 2 `s4_dod_2_8_10_opus_review.md` §B.1–B.5 (`R-CAT1-1..14`, `R-CAT3-1..3`), plus the WP prompts `s3_cat_1_prompt.txt` and `s3_cat_3_prompt.txt` (file ownership).
- **Date:** 2026-12-19.

## R2 VERDICT (current): **PASS**: P0 = 0 · P1 = 0 · P2 = 2 · P3 = 4

R1 P1-1 is closed at `71e89678`. Both remaining P2s are non-blocking under Lead dispositions: P2-1 is tracked as follow-up WP `S3-CAT-4-EXPORT-GATE-WIRING`, and P2-2 is waived per the S2-6 precedent. The P3s are unchanged and informational. Evidence is in §8. Sections 1–7 below are the R1 report, kept for traceability.

---

# R1 report (SHA `3a3e1d74`)

## R1 VERDICT (superseded by R2): **FAIL**: P0 = 0 · P1 = 1 · P2 = 2 · P3 = 4

S3-CAT-1 is clean on its own. Every `R-CAT1` rule I could check holds, and independent analytic probes confirm it. The stack fails because of one P1 in S3-CAT-3. The per-kit T24 double entry (`R-CAT3-2/3`) is enforced only when the caller passes a `CatalogRegistry` object or an explicit `unlock`. The production call shape is different: `multi_implant_panel` calls `multi.local_catalog()`, gets a plain dict, and builds `AssessmentRequest` with `unlock=None`. That shape skips the T24 check completely. The catalog's own `drill_tip_length_mm` is then used for depth and the canal margin, even with ≥ 2 registered kits and no approved T24 row for the active kit.

---

## 1. SHA, scope and hygiene

| Check | Result |
|---|---|
| `git rev-parse HEAD` | `3a3e1d74…` ✅ |
| `tests/contracts/*` edits (`git diff 0f42418e 3a3e1d74 --name-only -- tests/contracts`) | **0** ✅ |
| `test_v2_29_drill_protocol.py`, `test_v2_52_geometry_p1_bridge_multi_drill.py` | untouched ✅ |
| Authorized fixture edits | `test_real_unlock.py`: the SYNTHETIC-derived catalog fixture is replaced by a clean fictional `TestDentalCorp` fixture with the same diameters and lengths, and no assertion changed. `test_v2_174:383` changes role `cortical`→`twist` (required by R-CAT1-4). `test_v2_41:252` and `test_v2_65:349` add `cat["note"]` to overwrite the SYNTHETIC note (required by the new planning-gate placeholder scan). No assertion was weakened ✅ |
| Files outside WP prompt ownership | `ivn/report_data.py` (+7 lines, R-CAT1-14 fields in commit `0a8c87c0`). It only adds read-only fields, but it is outside the S3-CAT-1 4-file list. The Lead should acknowledge it. |
| Python 3.9 AST (`ast.parse(feature_version=(3,9))`) on all 13 changed `.py` | 13/13 OK; all production files have `from __future__ import annotations` ✅ |
| New bare `except:` / broad `except Exception` in production diff | **0**. The new handlers are narrow: `ValueError`, `OSError`, `FileNotFoundError`, `UnicodeDecodeError`, `RecursionError`, `SetupError` ✅ |
| `scripts/check_portability.py` | `OK: 0 portability violations found.` ✅ |
| `scripts/check_windows_readiness.py --strict` | `343 files, 0 findings (strict)` ✅ |
| `scripts/check_wp_gate.py --wp S3-CAT-1` / `--wp S3-CAT-3` | **FAIL**: `Missing DONE file` for both (see P2-2) |

## 2. Independent test runs

The environment was `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv`, `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN:$PWD/scripts"`, `-o addopts=""`, with no `-n`. `import ivn` resolves to this worktree.

| Suite | Result |
|---|---|
| Mandated 7 files (`test_s3_cat_1…`, `test_s3_cat_3…`, `test_real_unlock.py`, `test_v2_29`, `test_v2_52`, `test_v2_41`, `test_v2_65`) | **262 passed** in 141 s ✅ |
| `tests/contracts` | **382 passed** in 279 s ✅ |
| Broad regression: the 76 test files that import `catalog` / `real_setup` / `drill_protocol` / `multi_implant_step` / `real_unlock` / `report_data` / `real_setup_dialog` | **Partial**: stopped at the 30-minute wall clock after reaching **41%** (~2,200 tests). That partial run had **0 failures and 0 errors**; the rest of the suite was not run, per Lead instruction |

## 3. S3-CAT-1: `R-CAT1-1..14`

Independent probes were written outside the repo (`/tmp/clusterD_probe/probe_drill.py`, `probe_prov.py`). The expected outcomes are hand-derived, not copied from the WP tests.

| Rule | Evidence | Status |
|---|---|---|
| R-CAT1-1 single source | `drill_protocol` imports `_ALLOWED_DRILL_ROLES`, `_DRILL_ROLE_STAGE`, `_PARTIAL_DEPTH_DRILL_ROLES`, `_SHA256_LOWER_RE` from `ivn.catalog`. The probe confirms `dp._X is C._X` for all three tables, and `drill_protocol` has no local role table. | ✅ |
| R-CAT1-2 stage rule | All 9 probe cases match: first stage ≤1 (`initial`/`lance`/`pilot`), last stage ≥3, stages non-decreasing, diameters strictly increasing (exact `Fraction`), `len ≥ 3`, unknown role rejected. A duplicate `pilot` is also rejected, which is stricter than the ruling and acceptable. | ✅ |
| R-CAT1-3 partial-depth | `cortical` mid-sequence and `countersink` as the last step both raise the exact ruling text. `tap`, `initial` and `lance` are accepted under full-depth rules. | ✅ |
| R-CAT1-4 catalog parity | `DRILL_PARTIAL_DEPTH_ROLE_UNMODELLED` is an error. `SHORT_DRILL_PROTOCOL` was raised from warning to error. First/last stage and duplicate-pilot rules are mirrored (`catalog.py` ~3644-3671). `drill_stop` and `available_drill_lengths_mm` are now required, matching `build_drilling_sequence`. | ✅ |
| R-CAT1-5 contract parity | `test_s3_cat_1…` covers READY_FOR_L6 → `build_drilling_sequence` success, plus a `GuideError` for each rejection code. Green. | ✅ |
| R-CAT1-6 declared order | The `step_index` contract holds: if any step declares it, all must, as exactly `1..N` in declared order. Declared order must also equal strictly increasing diameter order, otherwise `GuideError`. A `bool` `step_index` is rejected. `enforce_declared_order=True` rejects a misordered table. **Legacy (no `step_index`, flag False) still re-sorts silently**, as allowed by the WP prompt to keep `test_v2_29` green. See P3-1. | ✅ (with P3) |
| R-CAT1-7 flush | `drill_protocol:193` strict `>` is unchanged. Probe with total = 19.0 mm: exact flush is rejected, −1 ULP (18.999999999999996) is rejected, +0.1 is accepted. The catalog emits a `DRILL_FLUSH_SHOULDER_NO_COLLAR` error, and a sub-micron or zero `collar_height_mm` gives `DRILL_COLLAR_HEIGHT_MISMATCH`. | ✅ |
| R-CAT1-8 no PHI carve-out | `scan_catalog_phi` is unchanged. A URL with a 12-digit run is still blocked (`PHI_NATIONAL_ID`). | ✅ |
| R-CAT1-9 URL validator | 18/18 probe URLs are classified correctly. Rejected: `http`, `file`, `data`, `javascript`, userinfo, query, fragment, IPv4, IPv6, decimal and hex IP, `localhost`, uppercase scheme, port 0, non-ASCII host, `\@` confusion, and length > 512. | ✅ |
| R-CAT1-10 field rules | Lowercase SHA-256, real calendar date, timezone-aware `verified_at` that is not in the future and is ≥ `publication_date`, page refs as `int ≥ 1` (bool rejected), `human_verified` of exact type `bool`. All probes pass. | ✅ |
| R-CAT1-11 governance | `SYNTHETIC-REVIEWER-1` and `synthetic-…` are rejected (NFKC + Cf-stripped prefix check before `_validate_reviewer`). `claude` is rejected as `verified_by` and `Claude Opus` as `transcribed_by`. `BAC-SI-TAI-MAY` is accepted. | ✅ |
| R-CAT1-12 strict mode | `strict_provenance` requires `human_verified is True` and that `not_real_clinical_products` / `is_template` are false or absent. No tool writes `human_verified`, `verified_by` or `verified_at` (grep of the production diff). | ✅ |
| R-CAT1-13 two gates | The planning gate (`validate_catalog_planning_subset`: PHI/F06/placeholder/units/implant geometry) is wired into `real_catalog_status()`. The export gate (`require_guide_ready=True` → `READY_FOR_L6` + `strict_provenance` + `clinic_unlock_allowed`) is implemented, and its reasons use only codes and field paths. **It has zero production callers** (see P2-1). | ⚠️ logic ✅, wiring ✗ |
| R-CAT1-14 binding | `ProtocolKitSpec.document_revision` / `document_pdf_sha256` are validated as pairs (lowercase hex). `report_data` emits both in the table and the PDF section. **No production adapter populates them** (see P2-1). | ⚠️ logic ✅, wiring ✗ |

## 4. S3-CAT-3: `R-CAT3-1..3`, registry and UI

| Item | Evidence | Status |
|---|---|---|
| Registry integrity | `_read_regular_file_bytes_no_symlink` uses `O_NOFOLLOW`, `fstat` `S_ISREG`, and a 16 MiB cap. `_has_symlink_in_chain` checks every prefix, including `..`, and Windows reparse points / `isjunction`. Entry paths reject `..`, UNC, `file:`, foreign drives and control characters, and must sit strictly inside the registry directory. Each catalog's SHA-256 is checked against the registry. Unknown keys are rejected, `kit_ref` must be unique, and SYNTHETIC or sentinel `kit_ref`s are rejected. | ✅ |
| Atomic writes | `register_catalog` and `save_catalog_registry` write through the existing `_write_files` (staged and synced, with rollback). Slugs get a hash suffix to avoid cross-kit collisions. | ✅ |
| Zero synthetic fallback | `local_catalog()` raises when the registry is empty or missing in registry mode, and does not fall through to the single file. `_load_single_catalog_entry` → `validate_catalog` → `_check_clinic_catalog_guards` (PHI + placeholder). | ✅ |
| R-CAT3-1 schema | Scoped rows `{"key":"safety.drill_tip_length_mm","scope":{"kit_ref":…}}`. The scope must be exactly `{kit_ref}`. Sentinels (`per_catalog`, `*`, `all`, …) and SYNTHETIC are rejected. Each row goes through `_check_threshold` → `_validate_reviewer`. Mixing scoped and unscoped rows is an error. An unscoped row with ≥ 2 registered catalogs is an error. | ✅ |
| R-CAT3-2 `check_pair` | Looks up the row for `catalog.drill_kit.kit_ref` and keeps the exact `!=` comparison. A missing row raises a hard `SetupError`. There is no fallback to another kit's row or to the catalog value. `install()` runs `check_registry_unlock` over **every** registered entry. | ✅ |
| R-CAT3-3 active-kit resolution | With a `CatalogRegistry` source, `resolve_row_kit_and_t24` and `resolve_site_drill_canal_margin` work: tip 0.5 → 0.8 shifts depth and canal clearance by exactly 0.3 mm, and an unbound or blank `kit_ref` fails closed. **Not enforced for the production dict + `unlock=None` shape** (see P1-1). | ✗ |
| `real_setup_dialog.py` | The read-only selector and summary sanitize every token through `_sanitize_ui_status_text`, show only 12-character SHA prefixes and no host paths, and only accept SHA prefixes that are 64-character hex. The Save button is disabled when the registry has an error or `check_registry_unlock` fails (≥ 2 kits). It never touches `ReviewGraph` (grep of the diff shows 0 hits for approve/ReviewGraph). | ✅ |

## 5. Findings

### P1-1: Per-kit T24 double entry is bypassed on the production multi-implant path (`R-CAT3-2/3`)
- **Where:** `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py:713` (`checked_sites`) and `:1007-1011` (`AssessmentRequest.evaluate`).
  `unlock_doc = _load_unlock_doc(None) if (unlock is None and isinstance(catalog, real_setup.CatalogRegistry)) else unlock`. When `catalog` is a plain dict and `unlock is None`, `unlock_doc` is `None` and `check_pair` is **never called**. The `DrillKitSpec` is then built from the catalog's own `drill_tip_length_mm`.
- **Production call shape:** `ui/multi_implant_panel.py:639` sets `self.catalog = multi.local_catalog()`, which is a dict (the active kit's catalog). `:858` calls `AssessmentRequest.for_session(..., self.catalog, ...)` without `unlock`. Neither file passes `unlock`.
- **Reproduction** (`/tmp/clusterD_probe/probe_t24_bypass.py`): two kits are registered (`KIT-ALPHA` 0.5 mm active, `KIT-BETA` 0.8 mm) and the probe calls `multi.checked_sites((row_a,), multi.local_catalog(), 8.0)`:
  - no unlock file on disk → **ACCEPTED**, tip 0.5 taken from the catalog;
  - unlock on disk with a **wrong** scoped T24 (`KIT-ALPHA`: 0.9) → **ACCEPTED**;
  - **unscoped** legacy T24 on disk with 2 registered → **ACCEPTED**;
  - control: the same wrong unlock with a `CatalogRegistry` source → rejected (`SetupError … không khớp`).
- **Why it is P1:** `register_catalog(..., set_active=True)` performs no unlock cross-check. A newly registered kit can therefore become active and drive the multi-implant depth and canal-margin evaluation with a drill-tip value that no doctor ever approved independently. That is exactly the "never fall back to the catalog value" failure that Opus §B.4 forbids, and it is the bypass the S3-CAT-3 fix commit claims to close. The new tests cover `checked_sites(dict, unlock=<explicit>)` and `checked_sites(registry, unlock=None)`, but not `checked_sites(dict, unlock=None)` with ≥ 2 registered catalogs.
- **Required fix (in S3-CAT-3 scope, `multi_implant_step.py` only):** for any non-simulation catalog source (a `CatalogRegistry`, or a dict that is not the `simulation_catalog()` kit), load `real_setup.unlock_path()` fail-closed when `unlock is None` and run `check_pair` with the effective registered count. Keep simulation explicit, for example with a `simulated=True` flag or `is_simulated_kit`. Add a regression test for dict + `unlock=None` + 2 registered + {missing, wrong, unscoped} unlock, all of which must raise. Optionally make `register_catalog(set_active=True)` refuse activation when the on-disk unlock has no valid row for the kit.

### P2-1: The R-CAT1-13 export gate, R-CAT1-14 binding and R-CAT1-6 flag have no production consumer
`real_catalog_guide_export_status()` / `require_guide_ready=True`, `ProtocolKitSpec.document_revision` / `document_pdf_sha256`, and `enforce_declared_order` have **zero callers** outside tests. The real drill-sequence adapter `ui/main_shell.py:40-249` (`build_verified_drilling_sequence_for_session`) is outside both WPs' file ownership. It still:
- uses the planning gate `real_catalog_status()`;
- builds `DrillSpec` without `step_index`;
- never sets the provenance fields.

As a result, real exported drill sequences do not yet require `READY_FOR_L6` plus strict provenance and do not name the vendor document revision. The logic is correct and tested, so this is a wiring gap rather than a defect. The safety gates downstream (`drill_protocol` rules, `ReviewGraph`) still apply. It must still be closed by a follow-up wiring WP (owner: `main_shell.py` / `guide_export_panel.py`, together with R-CAT3-5) **before DoD #8 is declared closed on the real path**.

### P2-2: Process gates are not met
- `check_wp_gate.py --wp S3-CAT-1` and `--wp S3-CAT-3` FAIL because `S3-CAT-{1,3}_DONE.md` are missing (no `BSR_READ` / `OSS_READ` / `REAL_CASES` fields).
- Opus §E requires S3-CAT-3 to run under `PythonSlicer` on `real_lower` / `real_upper`. `PythonSlicer` is not available on this host, and this audit ran **synthetic, unit-level verification only**.
- The Lead needs to issue an explicit waiver, following the S2-6 precedent, or supply the DONE files and live-Slicer evidence.

### P3-1: Legacy silent re-sort is still present
When `step_index` is absent and `enforce_declared_order` is False, `build_drilling_sequence` still sorts by diameter. The WP prompt permitted this for `test_v2_29` compatibility, and the commercial-catalog validator enforces declared order upstream. It becomes a real R-CAT1-6 gap only because the production adapter (P2-1) never sets the flag.

### P3-2: Full-ancestor symlink rejection can lock out legacy real catalogs
`_has_symlink_in_chain` rejects a symlink or junction anywhere in the ancestor chain of the default `CONFIG` path. Only `/var`, `/tmp` and `/etc` are exempt on macOS. It is applied to the legacy single file too, which used to be read with `read_json`. A workstation installed under a junctioned or redirected directory would therefore fail closed for every real catalog. This is safe-direction behaviour, but it is an availability risk to check on Windows.

### P3-3: Underscore-prefixed keys skip the placeholder scan
`scan_placeholder_markers` skips keys that start with `_`. This is pre-existing, and it is now part of the planning gate. A `"_note": "SYNTHETIC…"` key would not be flagged. The impact is low.

### P3-4: Registry and single-file catalog sources are disjoint
`real_unlock.real_catalog_status()` (single-implant planning and the `main_shell` drill path) reads only `IVN_REAL_CATALOG_FILE` / `real_catalog.local.json`. The multi-vendor registry is consumed only by `multi_implant_step` and the dialog. This is acceptable for the current scope (R-CAT3-5 was deferred), but it should be unified in the wiring WP from P2-1.

## 6. Verification level
- This audit is **synthetic / unit-level plus independent analytic probes**. It did not use live 3D Slicer, did not run `real_lower` / `real_upper`, did not run on Windows, and does not constitute clinical acceptance.
- Probes live outside the repo in `/tmp/clusterD_probe/`. No source or test file was modified. The only file written is this report.

## 7. Re-audit conditions for PASS
1. Fix P1-1 in `multi_implant_step.py` and add the missing negative tests (dict + `unlock=None` + ≥ 2 registered with a missing, wrong or unscoped T24 must raise; the simulation path stays explicit).
2. The Lead either waives P2-2 explicitly (DONE files and PythonSlicer `real_lower` / `real_upper`) or supplies the evidence.
3. Track P2-1 as a named follow-up WP before DoD #8 is closed on the real export path.


---

## 8. R2 delta verification (`3a3e1d74..71e89678`)

### 8.1 Scope and hygiene
| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `71e89678` ✅ |
| Files changed | 2 files, both owned by S3-CAT-3: `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py` (+41/−8) and `tests/test_s3_cat_3_multi_catalog_t24.py` (+138/−0) ✅ |
| `tests/contracts/*` edits | **0** ✅ |
| Python 3.9 AST (`feature_version=(3,9)`) on both files at `71e89678` | OK ✅ |
| New bare `except:` | **0** ✅ |
| `scripts/check_portability.py` | `OK: 0 portability violations found.` ✅ |
| `scripts/check_windows_readiness.py --strict` | `343 files, 0 findings (strict)` ✅ |

### 8.2 How the fix works (code read line by line)
- `_canonical_simulation_catalog()` is now the single source of the V2-21 demo kit. `simulation_catalog()` returns a fresh copy of it, so callers cannot mutate a shared object.
- `_strict_json_equal()` does a recursive structural equality with exact types: `type(x) is dict` / `list` (subclasses are rejected), `bool` is never equal to `int`, numbers must be finite, and dict keys must match exactly.
- `_is_simulation_catalog_dict()` returns True **only** when the input is an exact `dict` that is structurally equal to the canonical demo kit. Any extra key (for example a spoofed `"simulated": True`), any changed value, or a dict subclass therefore counts as non-simulation.
- `_resolve_unlock_for_catalog()` returns an explicit `unlock` unchanged. Otherwise it returns `None` (no check) **only** for the exact canonical demo kit. Every other source, whether a `CatalogRegistry`, a plain dict from `local_catalog()`, a `{kit_ref: catalog}` map, a mutated demo copy or a spoofed dict, goes through `_load_unlock_doc(None)`. That function reads `real_setup.unlock_path()` through `_read_regular_file_bytes_no_symlink`, so a missing file or a symlink raises `SetupError`.
- **Both** consumers now use the helper: `checked_sites` at `:750` and `AssessmentRequest.evaluate` at `:1044`. `evaluate` forwards the resolved `unlock_doc` and `eff_reg_count` into `checked_sites` and into `_check_common_path_extended`, which calls `checked_sites` for each pair. The 7–N site path is therefore covered too.
- When `unlock_doc` is not None, `checked_sites` runs `validate_catalog` on dict sources and then `real_setup.check_pair(active_catalog, unlock_doc, registered_catalog_count=_effective_multi_reg_count(...))`. For a single dict with no explicit count, `_effective_multi_reg_count` falls back to `real_setup._effective_registered_catalog_count(None)`, which is the **on-disk registry count**. This is why the unscoped-T24 rule for ≥ 2 kits fires even though the caller passes a bare dict.

### 8.3 Independent adversarial probe (`/tmp/clusterD_probe/probe_r2.py`, outside the repo)
Setup: two kits are registered on disk (`KIT-ALPHA` with tip 0.5, active; `KIT-BETA` with tip 0.8), and every case calls the production shape `multi.checked_sites((row_a,), multi.local_catalog(), 8.0)` with `unlock=None` unless noted. Expected outcomes were derived by hand, not copied from the WP tests.

| # | Case | Expected | Observed |
|---|---|---|---|
| P1 | dict, `unlock=None`, **no unlock file** (R1 bypass 1) | raise | `SetupError: Không tìm thấy cấu hình mở khóa hợp lệ` ✅ |
| P2 | dict, `unlock=None`, **wrong** scoped T24 (`KIT-ALPHA`: 0.9 vs 0.5) (R1 bypass 2) | raise | `SetupError: T24 … không khớp drill_kit của hãng` ✅ |
| P3 | `CatalogRegistry`, wrong T24 (R1 control) | raise | `SetupError … không khớp` ✅ |
| P4 | dict, **unscoped legacy** T24 0.5 with 2 registered (R1 bypass 3) | raise | `SetupError: Khi đăng ký >= 2 catalog, cấm dùng dòng T24 không có scope.kit_ref` ✅ |
| P5 | real dict spoofed with `"simulated": True`, wrong T24 | raise | `SetupError … không khớp` ✅ |
| P6 | demo copy with mutated tip (0.50001) | raise | `SetupError` (validate_catalog: missing manufacturer) ✅ |
| P7 | `dict` subclass wrapping the canonical demo kit | raise | `SetupError` ✅ |
| P8 | demo copy with `drill_tip_length_mm=True` (bool) | raise | `SetupError` ✅ |
| P9 | exact canonical `simulation_catalog()`, no unlock | accept (demo stays explicit) | accepted ✅ |
| P10 | dict, `unlock=None`, **matching** scoped T24 (`KIT-ALPHA`: 0.5) | accept | accepted ✅ |
| P11 | `CatalogRegistry`, matching scoped T24 | accept | accepted ✅ |
| P12 | `AssessmentRequest.evaluate` resolution sequence, dict + wrong T24 | raise | `SetupError … không khớp` ✅ |
| P13 | `AssessmentRequest.evaluate` resolution sequence, dict + unscoped T24 with 2 registered | raise | `SetupError … scope.kit_ref` ✅ |

All three R1 bypasses now raise `SetupError`. The matching per-kit T24 passes, and the canonical demo is still explicit.

One observation is not counted as a finding. A demo copy whose `available_drill_lengths_mm` is `[20.0, 25]` instead of `[20, 25]` is still treated as the canonical demo, because `_strict_json_equal` lets an `int` equal a `float` of the same value. The content is numerically identical (the same as a JSON round-trip), no T24-relevant value can differ, and the kit is `sim-kit`, which is not a real registered kit. There is no safety impact.

### 8.4 Targeted pytest (`.venv`, `-o addopts=""`, no `-n`)
```
PYTHONPATH="$PWD:$PWD/slicer/ImplantVN:$PWD/scripts" .venv/bin/pytest -o addopts="" -q \
  tests/test_s3_cat_1_provenance_and_drill_alignment.py tests/test_s3_cat_3_multi_catalog_t24.py
132 passed in 14.39s
```
The new regression test `test_p1_1_dict_catalog_with_unlock_none_enforces_per_kit_t24` covers dict + `unlock=None` + 2 registered + {missing, wrong, unscoped}, through both `checked_sites` and `AssessmentRequest`. Per the Lead's instruction, the 76-file broad suite was **not** re-run in R2. The R2 delta touches only `multi_implant_step.py`, and its other consumers are covered by the R1 contract run (382 passed) at the parent SHA.

### 8.5 Status of the R1 findings at R2
| ID | R2 status |
|---|---|
| **P1-1** per-kit T24 bypass on dict + `unlock=None` | **CLOSED** (§8.2–8.4) |
| P2-1 export gate, R-CAT1-14 binding and `enforce_declared_order` not wired | **OPEN, tracked**: Lead has named follow-up WP `S3-CAT-4-EXPORT-GATE-WIRING`, which must land **before DoD #8 is declared closed on the real export path**. Non-blocking for this merge. |
| P2-2 DONE files and PythonSlicer evidence | **WAIVED** by Lead (S2-6 precedent). `check_wp_gate.py --wp S3-CAT-{1,3}` still reports `Missing DONE file`. The Lead will record post-merge `record_evidence.py` in `.venv` and `PythonSlicer 3.9.10`. **This auditor did not observe the PythonSlicer run.** |
| `ivn/report_data.py` out-of-list (+7) | Acknowledged and approved by the Lead (read-only R-CAT1-14 fields) |
| P3-1 … P3-4 | Unchanged, informational. P3-1 and P3-4 should be folded into `S3-CAT-4-EXPORT-GATE-WIRING`. |

### 8.6 Verification level (R2)
The R2 evidence is synthetic, unit-level tests plus independent adversarial probes on macOS `.venv`. It included no live 3D Slicer run, no `real_lower` / `real_upper` run, no Windows run, and it does not constitute clinical acceptance. No source or test file was modified, nothing was committed, and the only file written is this report.
