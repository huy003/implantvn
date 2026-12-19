# S3-PERF-6b Independent Step 5 Audit — native C++17 `ivn_guide_vox` wired into `ivn/guide_body.py`

**Auditor:** Claude Opus 5.5 (max5x), a different session from the implementer. Source, tests and config were read-only. This report is the only file written.
**Audited:** `HEAD d685bf6c` vs merge-base `4179c12c` (`main`).
**Date:** 19/12/2026. **Host:** macOS arm64. `.venv` = Python 3.14.6, NumPy 2.5.5, no VTK. PythonSlicer = 3.9.10 (x86_64 under Rosetta), NumPy 1.26.4, VTK 9.2.

## Verdict

**VERDICT: PASS — P0 0 · P1 0 · P2 1 · P3 4**

The wiring is mathematically sound, and the CSG field matches the Python reference everywhere the sign or iso position can be affected. Fallbacks are clean: `tubes` is never applied twice. Hard `GuideBodyError` and boundary errors are not swallowed. No fail-closed invariant was weakened. There are two non-blocking caveats:
- Native and Python marching tetrahedra produce identical surfaces, but they triangulate them differently (P2-1).
- The real pipeline configuration gets no measurable speedup (P3-1).

Merge also needs the Lead WP-gate condition in P3-4.

## 1. Scope and governance

| Check | Result |
|---|---|
| Changed files vs `4179c12c` | PASS — exactly `ivn/guide_body.py` (+357/−39) and `tests/test_s3_perf_6b_guide_vox_wiring.py` (+977, new) |
| `tests/contracts/*` | PASS — 0 files touched |
| Fail-closed invariants (CS-2 thickness/gap gates, flush-shoulder/seat checks, `mesh_topology_report` closed-manifold + signed volume > 0, `n_components == 1`, `_VerifiedStlSelfInt` / `si_iso > 0` rejection, `edge_neg` boundary rejection, bore `min_rho_clipped`) | PASS — every gate is unchanged and runs on the final mesh whatever the backend |
| Py3.9 AST (`feature_version=(3,9)`) for both files | PASS |
| `git diff --check` | PASS |
| `scripts/check_windows_readiness.py --strict` | PASS — 371 files, 0 findings |
| `scripts/check_portability.py` | PASS — 0 violations |
| Bare `except:` | none. There are 2 `except Exception` in `_native_guide_vox_module`; they are deliberate optional-loader fallbacks only |
| `scripts/check_wp_gate.py --wp S3-PERF-6b-GUIDE-VOX-WIRING` | **FAIL — missing DONE file** (see P3-4) |

## 2. Mathematical, C ABI and fallback review

**Sleeve profile.** The C++ `eval_sleeve_housing_sdf` is the same 3- or 5-segment `(rho, t)` profile as `ivn.guide._profile` / `_signed_distance`. It has the same inside predicate, and the lip rule (`t >= h`, `t < total_h`, `rho < r_lip`) also matches. The coronal axis `-a_r` is normalised. The seat SDF is `_seat_sd` verbatim, and the bore is the same infinite cylinder `r - rho`.

The native validators (`lip_r > outer_r`, `seat_r ∈ (bore_r, outer_r)`, `0 <= shoulder <= total_h`, `bore_r < outer_r`) are all implied by the Python pre-checks. So no case that Python accepts is newly rejected. With `bore_radius = 0`, `has_bore = 0`, so the housing-only per-tube call cannot carve.

**Window frame.** The window centre is `R(t − org)` and the axes are the columns of `R·R_w`. This equals `WindowSpec.local`. `R` and `R_w` both have determinant +1. The `assert_rigid` tolerance of 1e-6 is tighter than the native 1e-4, so `_build_window_csg_spec` cannot newly reject a valid window.

**Order of operations.** Native computes `max(hard, max(win, min(F, tube)))`. Because `max` is commutative, this equals Python's `min → bore/seat → window` sequence. There are two differences, and both were checked:
- Native applies the housing over the whole grid without the `2s` cap.
- Native applies windows over the whole grid instead of the sub-box plus 3 cells.

They only change node values where both backends are already `> 2s` or `< −3s`. Measured on the real pre-iso fields (PythonSlicer, `real_lower` and `real_upper`, uninflated housing so native CSG is on):

| Metric | Result |
|---|---|
| Sign mismatches | **0** (1.57M and 1.50M nodes) |
| Max \|ΔF\| inside the `\|F\| < 2s` band | **1.5e-7 mm** (float32 rounding) |
| Max \|ΔF\| outside the band | 6.6 mm (expected: uncapped positive far-field) |

**Local housing cap (opening path, Call 1).** With `local_housing_cap=(opening_radius_mm is not None)`, the capped tubes are applied in Python first. Native then contributes only the hard bore/seat term, through `hard_buf` initialised to `lo_val`. I verified the bound: `lo_val < min(F_min, −max(outer_r, lip_r, total_h)) <= min(f_tube)`. So `max(fld, hard_buf)` leaves `fld` unchanged wherever there is no bore or seat.

This is exactly the Python input to `_smooth_opening`. The float32 overflow guard (`|cand_lo| < 0.5·f32max`, finite) falls back to the Python carve, and the tubes are already applied, so nothing is applied twice.

**Fallback and error paths.** `GuideVoxUnavailableError` is caught before `RuntimeError` at every site:
- In the tubes loop, a failed sleeve falls back to Python for that sleeve.
- `apply_housings` falls through to the Python path without re-applying tubes in the local-cap path.
- Iso extraction, the FE→MT retry and the self-intersection `alt` retry all fall back to Python MT.

`ValueError` / `RuntimeError` from the native code, including boundary-touch `rc=8`, becomes `GuideBodyError` and is never retried silently. The `MeshError` from FlyingEdges is re-raised unless it is a non-closed/Euler error, which matches the old `iso_surface(auto)`. A corrupt, empty, directory or missing dylib, or `IVN_DISABLE_NATIVE_GUIDE_VOX ∈ {1, true, yes, on}`, gives the Python path with `guide_vox_native=False`. All of these are covered by passing tests.

**Union with S3-PERF-3.** On retry, `iso_si_cert` / `alt_cert` are recomputed from exactly the `(vi, fi)` that is kept, using native or Python `alt`. `_verified_stl=iso_si_cert` therefore still binds the exported block-out mesh. `_min_unsigned_distance_pair` is untouched.

**C ABI.** `marching_tets` frees its handle in `finally`. `eval_sleeve_csg` runs in place on a C-contiguous float32 buffer, or on a contiguous copy that is written back. Non-finite input is rejected by native `rc=3` and becomes `GuideBodyError`. The kernel ABI and sanitizer coverage were audited in S3-PERF-6 and are unchanged here.

**SE(3) invariance.** The 1000 mm and 1500 mm far-origin invariance tests pass, with surface deviation < 1e-4 mm.

## 3. Runtime evidence

**Dylib.** Built from `native/ivn_guide_vox/build_guide_vox.py --arch universal --out-dir /tmp/audit_perf6b_lib`. `lipo` reports x86_64 + arm64; sha256 `e3b9b6f4…`. It loads cleanly in Rosetta PythonSlicer. The directory was deleted afterwards.

**`.venv` tests.** `pytest -o addopts="" -q` on `tests/test_s3_perf_6b_guide_vox_wiring.py` + `tests/test_s3_perf_3_guide_build_phase1.py` (no xdist): **20 passed in 829 s**. `import ivn` resolves to this worktree.

**PythonSlicer pytest.** Not completed. The same two files were started under PythonSlicer 3.9.10 + VTK 9.2 + pytest 8.4.2 (using `PY_CACHED`), but the run was cut off by the auditor's wall-clock limit after only 2 tests, both passing. No PythonSlicer pass count is claimed. The PythonSlicer evidence is the direct probes below.

**PythonSlicer real-case probes** (`LANG/LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1`, `real_lower` and `real_upper`). The exact `build_guide_body` kwargs were captured from `run_guide_from_pose` (spacing 0.23, block, opening r=1.362, unflanged seat) and replayed with a cold SDF cache.

Columns: **Build** = whether the build exported a mesh or was rejected. **Native engaged** = which backends the native library was actually used for. **Native vs Python** = surface agreement between the native-enabled and Python-only builds.

| Case | Config | Build | Native engaged | Native vs Python |
|---|---|---|---|---|
| `real_upper` | as pipeline (auto) | exported | none: `csg=python_inflated`, `iso=vtk_flying_edges` | `mesh_sha256` identical, and identical to `main` `4179c12c` (`794fbd16…`, `faf9e5d6…` for `final_opening=False`) |
| `real_upper` | no seat, opening, `final_opening=False`, auto | exported | CSG native, FE iso | sym-NN 9.5e-7 mm; surface 6.4e-7 mm; tri-set diff 0; Δvol 6e-10 |
| `real_upper` | no seat, opening, MT | exported | CSG + MT native | sym-NN 2.3e-6 mm; surface 5.6e-7 mm; Δvol 2e-9; Δbore 9e-9 mm |
| `real_upper` | as pipeline, MT | exported | MT native | sym-NN 1e-14 mm; but tri-set diff 11,864 and Δmin_thickness 0.016 mm (P2-1) |
| `real_lower` | all configs | rejected by the thickness gate in **both** backends and on `main` (pre-existing) | — | identical gate outcome; reported tmin differs only where `fail_fast` stops on a different sample (P2-1) |

**Synthetic multi-sleeve case** (2 sleeves with lip and seat on opposite sides, plus a window), `use_opening` False and True: sym-NN ≤ 2.7e-6 mm, centroid-to-surface ≤ 2.4e-7 mm, Δvol ≤ 2.1e-9, and seat, bore and window metrics within ≤ 1.2e-7 mm. The test asserts all of this.

**Speedup** (native vs Python `build_guide_body`):

| Setting | Iso extraction | Whole build |
|---|---|---|
| Synthetic 723k-voxel grid (`.venv`, SDF cached) | 0.402 s → 0.017 s (**23.6×**) | 22.0 s → 18.5 s (**1.19×**) |
| Real cases, MT (PythonSlicer) | 0.38–0.42 s → 0.02 s | **1.03–1.09×** |
| Real pipeline config (auto + VTK) | — | **≈1.00×** (main 13.0 s vs branch 13.1–13.3 s) |

The whole build is dominated by `final_checks` and self-intersection, which were not touched. An earlier "1.7–1.9×" reading was a warm-SDF-cache artefact and was discarded.

## 4. Findings

**P2-1 — Native and Python MT triangulate the same surface differently.**
- **What I found:** on the identical field, native `ivn_vox_mt_extract` and Python `_extract_isosurface` give vertices equal to 5e-15 mm. But they split 2-in/2-out Kuhn tetrahedra along different quad diagonals. Between 7% and 8% of the triangle set differs on real cases (10–12k triangles), and 4–5% on the synthetic case.
- **Why the surface still matches:** the quads are exactly planar under linear interpolation, so the surface is the same point set.
- **What it changes:**
  - `mesh_sha256` changes.
  - The sampling-based `min_wall_thickness` gate value moves: synthetic no-opening 1.7052 vs 1.6663 mm, and `real_upper` MT Δ0.016 mm. A borderline thickness gate could therefore resolve differently depending on whether the dylib is present.
- **Where it applies:** only with `iso_method="marching_tets"`, with auto and no VTK, or on FE→MT retry. The Slicer default path is not affected.
- **Test gap:** the parity test checks only face counts and vertex distances, so it does not catch this.
- **Fix:** make the C++ quad split use Python's ordering (stable inside-first sort, triangles `(q0q2, q0q3, q1q3)` and `(q0q2, q1q3, q1q2)`), and add a canonical triangle-set equality assertion. If that is not done, document that connectivity depends on the backend; it is already recorded in `checks["iso_backend"]`.
- **Why it does not block:** the gates are measured on the mesh that is actually exported.

**P3-1 — No speedup in the real Slicer pipeline.** An unflanged seat plus opening gives `housing_inflate > 0`, so CSG uses `python_inflated`; with VTK present, auto prefers FlyingEdges. `guide_vox_native` is therefore `False`, and the output and timing match `main`. The code comment "20–21× faster" refers to extraction only. Owner expectations for S3-PERF-6b should be set to: about 0% on the default path, and 3–19% for MT or uninflated configs.

**P3-2 — Exception type differs between backends.** Native MT failures surface as `GuideBodyError`, which the pipeline's `final_opening` retry loop catches (`except GuideError`). Python MT failures surface as `MeshOffsetError`, which is not retried. Both fail closed. In practice the case is unreachable because the `edge_neg` and empty-body checks run before iso.

**P3-3 — Native MT skips two checks that `iso_surface` performs.** It skips `_weld` and the per-call Euler check. Downstream checks still apply: closed manifold, signed volume > 0, `n_components == 1`, self-intersection and `check_prepared_surface`. The kernel's Euler behaviour was validated in the S3-PERF-6 audit. In every case measured, vertex and face counts were identical to Python, so welding was a no-op.

**P3-4 — WP gate.** `check_wp_gate.py --wp S3-PERF-6b-GUIDE-VOX-WIRING` FAILs because `outputs/agent_mailbox/to_claude/S3-PERF-6b-GUIDE-VOX-WIRING_DONE.md` is missing (`BSR_READ` / `OSS_READ` / `REAL_CASES` / `GENERALIZATION`). The DONE file is outside the 2-file scope. Before merge, the Lead must either add it, citing the real-case evidence above, or record an explicit waiver in `DECISIONS.md`. This follows the S3-PERF-2/3 precedent.

## 5. Clean-room cross-check (4 archives)

- **BSR.** `~/Desktop/blue/x/kb/K3_guide_dossier.md:40` builds the guide from a volume with marching cubes (`guide::CGuideVolume : CMCVolume, IMarchingCubesFunctor`). `docs/research/R-14_blueskyplan_deep_l3.md:41` describes the `0x140b0f150` chain: marching cubes → keep largest component → Taubin → decimate → hug.
- **Parity audit.** `~/Desktop/implant/parity_audit/ALGORITHM_TRANSFER_MATRIX.csv` E02/E03/E04: sleeves are united at volume level (min/max fields), the bore is `0.5(d1+g)`, and ImplantVN uses an exact SDF (`CAI_TIEN`). The native CSG keeps exactly these semantics.
- **OSS.** `dentistry-implant-planner/worker/meshes.py:148` and `mouthtwin/scripts/build_reference_anatomy.py:53` use skimage `measure.marching_cubes`. `SlicerAutomatedDentalTools/.../GenerateVTKfromSeg.py:44` uses `vtkDiscreteMarchingCubes`. None of them implements Kuhn MT or analytic sleeve CSG, and no copied code was found.
- **Assessment.** The approach is an independent Kuhn 6-tetrahedron MT (no ambiguous cases, so the output is watertight) plus analytic CSG. It does not replace BSR's marching-cubes semantics in the default path, because FlyingEdges stays the default with VTK.

## 6. Level of evidence

Synthetic + analytic tests, plus direct PythonSlicer probes on `real_lower` and `real_upper`. **Not done:** full `pytest -q`, a completed PythonSlicer pytest run, Windows/MSVC, and clinical sign-off. The output is RESEARCH ONLY and still needs physician review (`ReviewGraph`).

Temporary artefacts (`/tmp/audit_perf6b_lib`, `/tmp/audit_perf6b_probe`, `/tmp/audit_perf6b_main`) were deleted after the audit.
