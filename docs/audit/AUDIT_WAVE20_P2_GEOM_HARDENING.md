# Independent Delta Cross-Audit — `WAVE20-P2-GEOM-HARDENING`

- **Audited Commit (HEAD):** `6a0c9425149ac9ce31ce7db97228d8a77068562a` (`team/WAVE20-P2-GEOM-HARDENING`, authored by Anthropic Claude Sonnet 5.5 High)
- **Base Commit:** `dbc3ca95` (`git diff dbc3ca95..6a0c9425`: 6 files changed, 434 insertions(+), 7 deletions(-); 70 production insertions across 5 files; 0 `tests/contracts/` changes)
- **Auditor:** Google Gemini 4 Neon High (independent cross-vendor delta auditor)
- **Date:** 2026-12-18
- **Findings Summary:** **0 P0 / 0 P1 / 0 P2 / 2 P3**
- **Final Decision:** **`VERDICT: PASS`**

---

## 1. Executive Summary & Evidence Table

All three scoped P2 geometry hardening fixes in `dbc3ca95..6a0c9425` were verified by line-by-line code inspection, dual-runtime test execution (`.venv` + `PythonSlicer 3.9.10`), Python 3.9 AST validation, and an independent adversarial probe. No P0, P1, or P2 defects were found.

| Scope Area | Files Audited | Independent Verification Performed | Result |
|---|---|---|---|
| **1. `print_model` SE(3) flat-slab slack** | `ivn/print_model.py` (`_hollow`, lines 663–667) | Verified `tol = 1e-9 * max(1.0, \|\|frame[:3,3]\|\|, max(extents))`. Probed flat open slab (`base=4, wall=2`) at identity + 32 random `SO(3) + 1000 mm` poses → identical `MeshError("Không đủ chỗ cho hai thành và khoang rỗng")` on all 33 poses. Verified thin slab (`ptp_z = 0.01 mm`, `min(extents) = 4.01 >> 4.0 + 1e-6`) passes the line 666 guard at identity + 8 `SE(3) 1000 mm` poses (no false rejection). | **PASS** |
| **2. Irrigation / drill stack-up boundary tol & collar wall bound** | `ivn/irrigation_drill_stackup_qc.py` (`_boundary_tol`, `_wall_remaining_upper_bound_mm`, `SleeveIrrigationVentSpec.validate`, `_evaluate_failure_reasons`, `_compute_irrigation_drill_stackup`), `slicer/ImplantVN/ImplantVNLib/logic/irrigation_drill_stackup_step.py` (`_verify_single_qc`) | Verified exact `_boundary_tol(thr) == 1e-12 * max(1.0, abs(thr))` parity between core and step; step binds `_bound_compute_stackup` & `_bound_eval_reasons` at import and passes its own `_boundary_tol` on both recomputation (`L489`) and stored-metric cross-check (`L536`). Probed all 3 checks (`sleeve_wall_remaining_mm`, `cumulative_axial_overshoot_linear_mm`, `worst_case_vital_clearance_mm`) at `thr`, `thr ± 5e-13`, `thr ± 2*tol`, and large scale (`15.0 mm`, `tol = 1.5e-11`): 100% core/step parity. Probed `_wall_remaining_upper_bound_mm = max(r_out - r_in, sleeve_len) + 1e-9` across both branches (`sleeve_len > r_out - r_in` and `r_out - r_in > sleeve_len`) and `has_irrigation_vent=False`. Verified step rejects forged `sleeve_wall_remaining_mm = 5.0 + 2e-9` even with `SleeveIrrigationVentSpec.validate`, `IrrigationDrillStackupQC.validate`, `irr_core._wall_remaining_upper_bound_mm`, and `irr_core._boundary_tol` all monkeypatched. | **PASS** |
| **3. Provisional pick-up eccentric base offset** | `ivn/provisional_pickup_qc.py` (`PickupCylinderSpec`, `_compute_pickup_metrics`), `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py` (`_verify_and_serialize_qc`) | Verified `base_buccolingual_offset_mm: float = 0.0` default preserves backwards compatibility and subtracts cleanly in both core (`L890`) and step (`L592`). Verified `__post_init__` coerces exact `int`/NumPy float scalars to exact `float` and rejects `bool`, `np.bool_`, `float` subclasses, `str`, `None`, negative (`-1e-12`, `-0.1`), `NaN`, `±Inf`, and `> 1.0e6`. Verified `validate()` and step `_exact_float` reject non-exact `float` (including forged `int`, `bool`, `float` subclass) and out-of-domain values even with `PickupCylinderSpec.validate` & `ProvisionalPickupQC.validate` patched to no-ops. Verified step rejects forged `PASS` + inflated `min_acrylic_wall_mm` under no-op `validate()`. Verified `SE(3) 1000 mm` invariance across 20 random poses (`< 1e-12 mm` drift), `json.dumps(..., allow_nan=False)`, and PHI/F06 + governance flags (`phi_free=True`, `evidence_tier="ESTIMATED"`, `review_mode="draft_ai"`, `requires_doctor_confirmation=True`, `not_for_clinical_use=True`). | **PASS** |
| **4. Cross-cutting & dual-runtime gates** | All 6 changed files | `git diff --name-only dbc3ca95..6a0c9425 -- tests/contracts/` is empty. `PythonSlicer 3.9.10` AST parse passed on all 6 changed files (`PY39_AST_OK 6`). Targeted pytest suites passed on both runtimes (see §2). | **PASS** |

---

## 2. Test & Probe Execution Evidence

1. **`.venv` targeted pytest (without `IMPLANTVN_DEMO_BUNDLE_DIR`):**
   - Command: `PYTHONPATH=".../AUDIT-WAVE20-P2-GEOM-HARDENING:.../AUDIT-WAVE20-P2-GEOM-HARDENING/slicer/ImplantVN" .../implantvn/.venv/bin/python -m pytest -q tests/test_wave20_p2_geom_hardening.py tests/test_v2_152_irrigation_and_drill_stackup_qc.py tests/test_v2_163_provisional_pickup_cylinder_qc.py`
   - Result: `162 passed, 1 failed` — the sole failure was `test_review_graph_immutability_and_real_lower_upper_bundles` due to missing `IMPLANTVN_DEMO_BUNDLE_DIR` env var in the clean worktree.
2. **`.venv` real-bundle test (with `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):**
   - Result: `1 passed, 122 deselected in 9.71s` → **163/163 targeted `.venv` tests PASS**.
3. **`PythonSlicer 3.9.10` targeted pytest + AST check:**
   - Command: `.../Slicer.app/Contents/bin/PythonSlicer -m pytest -q -o addopts="" tests/test_wave20_p2_geom_hardening.py`
   - Result: `16 passed in 6.25s`; `ast.parse` on all 6 changed files → `PY39_AST_OK 6`.
4. **Independent Adversarial Geometry & Monkeypatch Probe (`.venv`):**
   - `PROBE_1_PRINT_MODEL: OK` (32 `SE(3) 1000 mm` flat slabs identical `MeshError`; `0.01 mm` thin slab passes line 666 guard across identity + 8 `SE(3)` poses).
   - `PROBE_2_IRRIGATION: OK` (boundary parity `±5e-13` & scale `15 mm`, both wall-bound branches, `has_vent=False`, monkeypatch + core-global-patch immune).
   - `PROBE_3_PROVISIONAL_PICKUP: OK` (type/domain validation, monkeypatch forgery attacks A+B, `SE(3)` 20 poses, JSON `allow_nan=False` & PHI/F06).

---

## 3. Non-Blocking P3 Observations (Informational Only)

1. **`P3-1` — Stale helper docstring (`ivn/irrigation_drill_stackup_qc.py:637`):** `_evaluate_failure_reasons` still reads `"""Use the import-bound geometry tolerance and exact scalar safety limits."""`, whereas lines 657–669 now apply `_tol(...)` symmetrically to the three scalar limits as well (matching `_boundary_tol`'s updated docstring at line 82). Cosmetic only.
2. **`P3-2` — Diagnostic row schema omits `base_buccolingual_offset_mm` (`slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py:714-729`):** `_verify_and_serialize_qc` strictly validates `cd["base_buccolingual_offset_mm"]` and incorporates it into the independent `acrylic_wall` recomputation and tamper checks, while keeping the serialized `cyl_rows` dict keys backwards-compatible (so `base_buccolingual_offset_mm` is not echoed separately in `cases[i].cylinders[j]`). Acceptable for schema stability; consider surfacing in a future schema version if UI/report consumers need to display the offset separately.

---

## 4. Verdict

**`VERDICT: PASS`** (`0 P0 / 0 P1 / 0 P2 / 2 P3`) — Commit `6a0c9425` (`team/WAVE20-P2-GEOM-HARDENING`) is cleared for integration.
