# AUDIT-V276R — Independent Adversarial Re-Audit of `V2-76` R2 (`75f2202`) — Gemini 4 Neon Extra
VERDICT: PASS (0 P0 · 0 P1 · 0 P2 · 2 P3)
Level: adversarial `SE(3)` counterexamples + `real_lower`/`real_upper` in `.venv` (Py 3.14.6) & headless `PythonSlicer 3.9.10`; 0 edits to code/tests; no Slicer GUI, no Windows, no clinical validation.

## 1. Scope, Integration & Gates (all Python wrapped via `resource_guard.py --kind python --wait`)
- **Scope:** `git diff 9ab646f..HEAD --stat` touches exact 5 code/test files (`guide_pipeline.py`, `pano.py`, `crown_bottom.py`, `prosthetic_step.py`, `test_v2_76_opus_sonnet_p2_hardening.py`) + `V2-76_DONE.md` (`+706/-95`); `0` edits to `tests/contracts/`; `git merge-tree --write-tree main HEAD` clean (`642d8b6b28`, `0` conflicts). `ivn.__file__` & `ImplantVNLib.__file__` resolve inside `AUDIT-V276R` in `.venv` & `PythonSlicer 3.9.10`.
- **Pytest (`-q -n 1`):** 15 target suites (incl. `test_v2_56` & `test_v2_58`) = **`378 passed, 1 skipped, 0 failed`** (`264.50s`) + `tests/contracts/test_wp02_pano.py` = **`28 passed`** (`14.10s`) -> **406 passed, 1 skipped, 0 failed**.
- **4 static gates:** `AST_39_OK 5` · `check_portability.py`: `0 violations` · `check_windows_readiness.py`: `266 files, 0 findings` · `check_wp_gate.py --wp V2-76 --base main`: `OK`.

## 2. Verification of All `AUDIT-V276` Closures (`.venv` & `PythonSlicer 3.9.10`)
- **`P1-1` (`ivn/pano.py` — CLOSED):** `test_v2_56` `test_audit_v256_p0_pn1_pn2_continuous_pchip_jacobian_single_band_and_full_3d_so3_fdi` PASSES; `fit_arch_curve` -> `_validate_arch_curve` PASS at `25°/35°/45°` pitch; flat-tangent `dz`-smuggle, 3D sawtooth `dz`-smuggle (even with matching 3D tangents), and forged `4.0 mm` jump all FAIL-CLOSED (`PanoError`).
- **`P1-2` & `P3-2` (`ivn/guide_pipeline.py` — CLOSED):** Both `test_v2_58` P0 closed-mesh tests PASS; exact signed tetrahedral volume quadrature verified to `1.3e-15` on symmetric closed box (`0` triangulation artifact). All R1 bypasses (`reference_is_measured=False`, `reference_up_lps=(0,0,1)`) BLOCKED: `opus_seg(25,10,8, sh=0.35/0.50/0.80/1.20)` at `0°/-25°` (`10/10 SE(3) 1000 mm`), elliptical `25×10×8 sh=0.35` (`-15°/-25°`), `25×12×8 sh=0.35` (`0°`), `mode_a 25×7×18 sh=0.35/0.50`, `90°-rolled 25×10×7`, `mode_b1 32×9.2×22 sh=0.35/0.50`, sheared `52×12×9` (uniform/Gaussian), sheared `8×6×22`, and YZ/XZ-sheared closed boxes (`sh_xz=0.35/0.60/1.0`, while clean `52×12×9` box passes). `real_lower`/`real_upper` 5 slices PASS (`|none-pole|=0`, `SE(3) <=5.77e-15`).
- **`P1-3` (`ivn/pano.py` — CLOSED):** Zero-mean `112.6°/step` (`2252°` total turn) zig-zag & `8 mm` zero-mean S-wave BLOCKED 100% on `_validate_arch_curve(allow_collinear=False/True)` & `canal_continuity_from_mask` in both `.venv` & `PythonSlicer 3.9.10`.
- **`P1-4` & `P3-1` (`ivn/crown_bottom.py` — CLOSED):** 3D skew bow-tie `[[-2,-2,0],[2,2,0],[2,-2,z0],[-2,2,z0]]` BLOCKED **8/8 `SE(3) 1000 mm`** for `z0=0.20..1.50 mm` (`w[0]/w[1] <= 0.15`), `sz=0.4 mm` closed-slab bow-tie BLOCKED in `snap_margin_curve_geodesic`, negative/bad `vertex_ids` (`[-1,-2,-3,-4]`, `[0,1,-1,2]`, `"bad"`) BLOCKED; `tall_saddle` (`w[0]/w[1]=0.605`) & `real_lower`/`real_upper` IOS margins PASS (`nV=91/78`, `13.81/13.38 mm`).
- **`P2-1` (`prosthetic_step.py:332` — CLOSED):** `preview_margin_curve(..., frame="SLICER_RAS")` rejects `[[True,0,0],[0,2,0],[-2,0,0]]`, `"bad"`, `None`, `NaN` with `ProstheticStepError`.

## 3. Non-Blocking P3 Advisories
- **`P3-1` (`guide_pipeline.py:1819`):** `mode_b1` skips `thin_slab_clean` when `p0 in (8.5, 11.5]` (preserves curved CBCT `ant_p25` slices), so a synthetic tall `32×10×26 sh=0.35` block passes within the `22°` tilt cap (`21.89°` error).
- **`P3-2` (`crown_bottom.py:2162`):** Standalone `validate_closed_margin_loop` applies PCA projection for `w[0]/w[1] <= 0.15` (`z0 <= 1.50 mm`); deeper 4-pt tetrahedra (`z0 >= 1.60 mm`) are congruent in $\mathbb{R}^3$ to folded saddles without mesh context (surface crossings remain caught by `snap_margin_curve_geodesic`).

## 4. Verdict
**`VERDICT: PASS`** (`0 P0 · 0 P1 · 0 P2 · 2 P3`). `team/V2-76` R2 (`75f2202`) is approved for merge to `main` at synthetic/macOS headless-Slicer verification level.
