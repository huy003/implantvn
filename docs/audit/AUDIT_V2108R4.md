VERDICT: PASS

# Independent Adversarial Re-Audit — `AUDIT-V2108R4` (`V2-108` R5)
- **Audited Commit SHA:** `09d47fd` (`team/AUDIT-V2108`, as provided by Lead; `.git` outside CLI sandbox)
- **Main Base SHA:** `983516e`
- **Auditor:** Neon Extra (`gultra2`, independent re-audit of Carbon High R5 remediation)
- **Finding Counts:** `P0: 0 | P1: 0 | P2: 0 | P3: 2` — Both remaining `AUDIT-V2108R3` findings (`[P1-1R3]` and `[P2-1R3]`) are **CLOSED** with zero regressions across R1–R4 invariants. Ready for Lead headless `PythonSlicer 3.9.10` + `real_lower`/`real_upper` verification and merge.

## Static Gates & Test Execution (CLI Sandbox — Python 3.14.6, strict in-worktree imports)
- **In-worktree imports verified:** `ivn.__file__` and `ImplantVNLib.__file__` strictly inside `AUDIT-V2108` (in-memory `pydicom` + `pydicom.errors`/`pydicom.multival` stub used only for `ivn.case_store` / `ivn.geom.dicom_io` top-level imports).
- **Pytest:** `tests/test_v2_108_ap_spread_and_cantilever_biomechanics_qc.py` -> **`49 passed, 1 skipped, 0 failed`** (`12.74s`; sole skip is `test_14` external `real_lower`/`real_upper` bundles outside CLI sandbox — queued for Lead `PythonSlicer 3.9.10` + `.venv` run).
- **Static readiness gates:**
  - `python3 scripts/check_portability.py ivn slicer scripts` -> **`OK: 0 portability violations found.`**
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` -> **`Windows readiness: 269 files, 0 findings (advisory)`**
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) on `ivn/ap_spread_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/ap_spread_step.py`, `tests/test_v2_108_ap_spread_and_cantilever_biomechanics_qc.py` -> **`AST_39_OK 3`**.
  - Legacy ortho branding across the 4 V2-108 files: **`0`** branding hits (only geometry terms `orthogonalized`/`orthonormal` in `ap_spread_qc.py` and doc filename/checklist text in `V2-108_DONE.md`).
- **Step mirror parity:** Confirmed `ap_spread_step.py` (`_step_derive_verdict`, `_check_step_dataclass_dict`, governance flags, `allow_nan=False` JSON, `ReviewGraph` read-only) stays 1:1 aligned with `ivn/ap_spread_qc.py`.

## Verified Closed (`AUDIT-V2108R3`) + Adversarial Probe Results
1. **`[P1-1R3]` CLOSED (`ivn/ap_spread_qc.py:1151-1168,1207,1255-1261`):**
   - **Exact R3 repro (`[(-18,0),(0,3),(18,6),(0,20)]`, tilts `[0°,60°,0°,0°]`, endpoints `[(-20,-4),(20,2)]`, `max_distal_tilt_deg=45.0`):** Origin -> **`FAIL`** (`DISTAL_TILT_EXCEEDED`, `tilt=60.00°`, `ap=16.7687`, `cant=4.0000`) in both evaluator & `full_arch_ap_spread_diagnostics`; `24/24` permutations identical; **`50/50 FAIL`** under `SE(3) 1000 mm` on BOTH `lower` and `upper` jaws (`max_dtilt=2.84e-14°`, `max_dap=8.88e-14 mm`, `max_dcant=9.06e-14 mm`).
   - **Adversarial collinear/near-collinear fulcrums (`50x SE(3) 1000 mm` each):** 5-point oblique chord (`50/50 FAIL`), bilateral & narrow unilateral horizontal chords (`50/50 FAIL`), mid-ramp unilateral oblique (`r/a=0.175`, `50/50 FAIL`), exact `slope == 2.0` (`_FULCRUM_SLOPE_CAP`) chord (`50/50 FAIL` both jaws), `slope=1.999999` (`50/50 FAIL`) vs `slope=2.000001` (`50/50 PASS`, zero flips), piecewise chevron posterior chords on both legs (`50/50 FAIL`), stacked-2D-projection oblique midpoint & right endpoint (`50/50 FAIL`), oblique chord + parallel right/left walls (`50/50`), near-collinear `±1e-13 mm` perturbations (`50/50 FAIL`), non-orthogonal `anterior_dir_lps` (`50/50 FAIL`), all-collinear 3/4-imp (`50/50 FAIL`), exact `width_ratio=0.12`/`0.25` oblique boundaries (`0/50` flips), and zero-tilt/zero-cantilever exact boundary (`30/30 PASS`).
   - **Randomized collinear-chord fuzzer:** `200` random bilateral oblique collinear-chord arches (both jaws, 1–3 intermediate collinear sites) × `15` `SE(3) 1000 mm` poses (`3,000` runs) -> **`0` status/reason flips, `0` tilt flips, `0` AP drifts `>1e-9`, `0` depth violations**.
   - **Inverse non-fulcrum preservation (`50x SE(3) 1000 mm` each):** Parallel-wall `60°` premolars on BOTH left wall (`r=-18`) and right wall (`r=+18`), triple right-wall `1e-14` jitter, 3-imp V-arch (`ANT-L=(-15,4.9) 60°`), and 4-imp V-arch with collinear leg (`MID=(7.5,7.5) 60°`) all stay **`50/50 PASS` (`0.00°`)**.
   - **Prior R1–R4 non-regression:** `POST=(-7.4/-7.6)` (`FAIL`), Opus 45° cliff (`t=29.9/30.1`, `FAIL`, continuous), and C¹ unilateral width ramp (`hw=2.49/2.50/2.51 -> 19.9965/20.0/20.0`) all verified intact.
2. **`[P2-1R3]` CLOSED (`ivn/ap_spread_qc.py:278-288`):**
   - With `sys.modules["ivn.phi_f06_guard"] = None`: `HUraw`, `GVraw`, `huraw`, `gvraw`, `meanhu`, `maxgv`, all 32 stat-prefix tokens (`minhu..scoregv`), `HU<stat>`/`GV<stat>`, IPA small-caps (`ʜᴜraw`, `ɢᴠraw`, `meanʜᴜ`, `maxɢᴠ`), fullwidth, Cyrillic, combining diacritics, zero-width, and dotted/equals forms (`H·U850`, `G·V850`, `H·U_raw`, `G⋅V_raw`) are **ALL BLOCKED with `0` echo** (`__cause__ is None`) across `ArchImplantSite`, `evaluate_full_arch_ap_spread_qc`, and `full_arch_ap_spread_diagnostics`.
   - **Clean allowlist:** `89/89` clean Vietnamese & dental English labels PASS (`0` false positives), including `"Hàm dưới: răng 46"`, `"Hàm trên: răng 16"`, `"huấn_luyện_mô_hình"`, `"thu_1"`, `"chu_1"`, `"raw_scan_1"`, `"mean_ap_15"`, `"max_cant_10"`, `"human_review"`.

## Non-Blocking Informational Notes (`P3`)
1. **`[P3-1R4]` `ivn/ap_spread_qc.py:968,974` — `n_hull_vertices` collinear-edge count jitter under `SE(3) 1000 mm` (zero metric/verdict impact):** `_convex_hull_ccw` tests unscaled `_cross_2d(o, a, b) <= 1e-12` (mm²). On collinear hull chords (`36–100 mm`), `±1e-13 mm` `SE(3)` jitter yields `±3.6e-12 mm² > 1e-12`, toggling integer `n_hull_vertices` (`3` in 36/50 vs `4` in 14/50 on `[(-18,0),(0,3),(18,6),(0,20)]`) while all biomechanical metrics (`drift <= 1.59e-12`), `status`, and `failure_reasons` remain `50/50` invariant. Optional follow-up: scale collinearity threshold by edge length (`<= 1e-9 * hypot(b - o)`).
2. **`[P3-2R4]` `ivn/ap_spread_qc.py:281,287` — Exotic standalone fallback compounds (`ivn.phi_f06_guard = None`):** Gluing `raw` directly onto an interpunct-split unit without separator (`H·Uraw`, `G⋅Vraw`) or diacritic-stripped `xuong_loai_3` passes the standalone fallback (whereas `HUraw`, `GVraw`, `H·U_raw`, `G⋅V_raw`, `H·U850`, and diacritic `xương loại 2` are all blocked). Non-blocking; canonical `ivn.phi_f06_guard` also executes on `main`.

*Read-only audit compliance: created ONLY `docs/audit/AUDIT_V2108R4.md`; 0 edits to code/tests/mailbox; 0 temp scripts left in workspace. Pending Lead: headless `PythonSlicer 3.9.10` + `real_lower`/`real_upper` + `git commit`.*
