# AUDIT — S3-UX-13 Interactive Guide 3D Curve & Window UX (`b0861794`, base `main @ a9ec9d55`)

**Auditor:** Claude Opus 5.5 High (independent Step 5, separate session from the developer). Read-only: the worktree is unchanged at `b0861794`, only the developer's untracked `S3-UX-13_DONE.md` is present, and my `/tmp` probes are deleted.

## VERDICT: **PASS** — P0 0 / P1 0 / P2 2 / P3 5

Every lock on the checklist holds, the static gates are clean, and all suites pass in both runtimes. The new code fails closed everywhere I tested it.

The headline feature has one real limitation you should know before merging: **on the real cases, the custom rim is in practice always rejected when it surrounds the implant site** (P2-1). This is safe — it blocks rather than passing anything wrong — but it needs a follow-up WP on the IOS crop before the feature is useful at the chair.

> **Verification tier:** `.venv` (Python 3.14.6) plus Rosetta `PythonSlicer` 3.9.10 / Slicer 5.8.1 on macOS. Backend probes ran on `real_lower` and `real_upper`. The Live Run #18 GUI walkthrough on both cases was done by Blind Carbon, and it never drew a custom rim. **Not run on Windows. Not clinically validated. No doctor sign-off.**

## 1. Scope and diff purity — PASS
- `git diff a9ec9d55..b0861794 --name-only` returns exactly the 5 authorised files (962 lines added, 17 removed).
- No changes in `tests/contracts/*`, `ivn/`, `guide_window_panel.py` or `scripts/`.

## 2. Locks (#1..#7, #10, #14, R-UX-1..2, NIT-5) — all PASS

| Lock | Evidence |
|---|---|
| `_draw_rim` | `_clinician_allowed()` is the first guard. A new `IVN_GuideFootprint` is created by `AddNewNodeByClass` with no parent transform and with `SetSaveWithScene(False)`, and is recorded as panel-owned. |
| Surface binding | `bind_curve_surface_constraint` calls `SetCurveTypeToShortestDistanceOnSurface(model)`, then falls back to the 0-argument call plus `SetAndObserveSurfaceConstraintNode`. It never calls `SetSurfaceConstraintNode` or the deprecated `SetAndObserveShortestDistanceSurfaceNode`. |
| Binding in real Slicer 5.8.1 (my own probe) | With a transformed model: `bound=True`, curve type `shortestSurfaceDistance`, constraint node is the model, curve `ParentTransformNode=None`. With `None`: `bound=False`, `linear`, constraint cleared. With an empty model: `linear`. The Vietnamese fallback status is set. |
| `_clear_rim` | Removes control points only from nodes the panel owns (`_owned_rim_nodes` or `_suggested_rim`). For any other node it only deselects the picker. |
| `_custom_rim_ready` | Needs at least 3 control points, all defined, and not the suggestion. The 2-point lock in `test_v2_43_chairside_streamline` still passes. |
| `_options(include_custom_rim=…)` / `_snapshot(for_insertion=…)` | `for_insertion=True` is passed only at `_check_insertion` (`:1211`). Preview, `_preview_key`, `start_package` (`:3303`, `:3490`) and `:2841`/`:3676` keep the default. `test_v2_14_guide_ui_options` passes. |
| `assert_rim_within_cropped_mesh` | Exact barycentric point-in-triangle test in an orthonormal (u, v) plane, with a bounding-box prefilter per point. There is no convex-hull or whole-mesh AABB shortcut. It is called inside `measure_pose_insertion` whenever `edited_rim` is set, and raises `GuidePipelineError`. |
| Frames | Rim points come from `GetNthControlPointPositionWorld` converted RAS→LPS. The mesh comes from `mesh_from_model_node`, which applies the world pose. Both are world LPS, and the curve at scene root means no double transform. |
| Invalidation | `_export_key` contains `_node_key(rim)` (control-point positions), so editing the rim discards any in-flight or finished insertion result. |
| Irrigation tip depth | `guide_export_step.py:1292` now uses `max(float(s.tip_depth_mm) for s in steps)`. |
| `drill_protocol_panel.py` | The 6-argument positional `_format_compact_drill_status` is unchanged. It falls back to UNKNOWN when the line starts with `_UNKNOWN_QC_PREFIX` or disagrees with `overall_status`. `_preview` returns early when `drill_stop is None` and does not call `self.clear()`. |
| `main_shell.py` | Step 7 short title is `"Ứng viên trụ & Ghép xương"`. The bridge catches `except ImportError`, returns `impl(...)` directly (a `None` result is not sent to the legacy body), and turns exceptions into `None`. The impl does not exist on `main` yet, so the bridge is currently dormant. The old `:2519` silent `except: pass` is now `_LOGGER.debug`, and `test_s3_cat_4_export_gate_wiring` passes. |

## 3. Live Run #18 (`implantvn/outputs/doctor_qa/live_run18_b0861794/`)
- **telemetry:** `git_sha=b0861794`, `status=complete`, `overall_passed=true`, `dry_run=false`, `fast_mode=false`, tier `slicer_gui_real_samples_full`, cases `[real_lower, real_upper]`, Slicer 5.8.1 on darwin.
- **Health:** 0 Qt, VTK or traceback errors and 0 unexpected modals; `ui_freeze_alerts=[]`; PHI/F06 audit passed.
- **Report:** `PASS_WITH_P2`, mean 4.4/5 (scores 4/5/4/4/5). All 4 P2 tickets are outside this diff: scroll-into-view, the Caldwell-Luc hint wording, `real_upper` camera framing, and a 1.13 s synchronous sleeve check.
- **Gap:** the 42 recorded actions include `guide_insertion`, but only on the automatic path. There is no draw-rim, clear-rim or custom-rim insertion action (see P2-2).

## 4. Independent verification
| Check | Result |
|---|---|
| `.venv` pytest, all 11 listed files (`-o addopts=""`, worktree `PYTHONPATH`) | **174 passed, 3 skipped** (290.9 s). The 3 skips are VTK-only and local-bundle-only cases. |
| Rosetta `PythonSlicer` 3.9.10 (numpy 1.26.4; pytest 8.4.2 from the uv cache, nothing installed): 8 UI suites | **88 passed, 2 skipped**. The 2 skipped only because `IMPLANTVN_DEMO_BUNDLE_DIR` was unset. |
| Those 2 re-run with the bundle directory set (`test_s2_2_real_cases_demo_multi_sleeve_and_window_preview` on `real_lower` and `real_upper`) | **2 passed** (146.6 s) |
| `ast.parse` of all 5 files under 3.9.10 | OK |
| `check_portability.py` | 0 violations |
| `check_windows_readiness.py --strict` | 373 files, 0 findings |
| `check_wp_gate.py --wp S3-UX-13 --base main` | OK |

**Adversarial geometry probes on `assert_rim_within_cropped_mesh`: 31 of 31 expected outcomes.** A 32nd case (fractional face indices) was informational only; see P3-3.
- **Concave U-shape:** a point in the bay (inside the convex hull, off the mesh) is rejected. A point 0.0005 mm inside the bay is rejected. A point exactly on the bay edge passes, as does an exact vertex `(10,10)`. A point 1e-3 mm outside is rejected. Annulus: the hole is rejected and the ring passes.
- **Non-finite input:** NaN or inf in the rim, NaN in the vertices, NaN or inf in the axis, and a `1e308` axis (norm overflows) are all rejected.
- **Degenerate input:** zero axis, 2-component axis, 2 rim points, 2D rim, negative or out-of-range or empty faces, a string rim, and a wall parallel to the axis (zero projected area) are all rejected.
- **Tilted 45° axis, checked against the analytic answer (x shifts by −z):** `(9.5,5,+2)` lands at x=7.5 and passes; `(9.5,5,−2)` lands at x=11.5 and is rejected; the bay shifted onto an arm passes; an arm shifted into the bay is rejected. An axis of −Z gives the same result, and the near-+X reference-vector branch is correct.
- **Performance:** 304,200 faces × 400 rim points in 1.83 s.

**Real-case backend probe** (`PythonSlicer`, bench pose from `bench_a11_21_guide_speed.prepare`):
- **Control:** the cropped mesh's own vertices and triangle centroids pass. The function itself is correct.
- **`real_lower`:** the site centre and platform both fall outside the cropped mesh, which ends 3.79 mm short of the site (crop u spans 21.5–44.3, site u = 48.1). Only 0 of 56 auto-footprint points are inside. Rings of radius 2, 5 and 8 mm around the site are all rejected, as is a +60 mm offset rim.
- **`real_upper`:** the site centre is outside (2.81 mm from the nearest vertex). 10 of 54 auto-footprint points are inside. The 2/5/8 mm rings are rejected.
- **Automatic path on the same pose:** `real_lower` gives ESTIMATED over a region of only 21.22 mm² (fraction 0.0020); `real_upper` covers 83.76 mm².

## 5. Findings

**P2-1 — On real cases the custom-rim undercut measurement is fail-closed but practically unusable.** The rim check is correct. The problem is upstream and already existed: the crop built in `prepare_poses` / `_close_fixed_direction` does not cover the implant site on either real case, and on `real_lower` no part of it extends past the site on the +u side. As a result, any rim drawn around the implant on `real_lower` is BLOCKED with "Đường viền tự vẽ vượt ra ngoài vùng lưới IOS đã cắt…". That message wrongly points at the doctor's rim, which is in fact on the IOS. The developer's real-case evidence used a ~1 mm² triangle and a ~24 mm² hexagon placed inside the crop, so it never exercised a site-enclosing rim. The developer's own note raises the same `real_lower` crop issue. Recommend a follow-up WP: crop the ROI from the custom rim's extent, or extend the crop to cover it. Not a merge blocker, because it is safe.

**P2-2 — Run #18 did not exercise the new GUI path.** `telemetry.json` has no draw-rim, clear-rim or custom-rim insertion action; `guide_insertion` ran on the automatic path only. The new flow is covered only by Qt mocks, a headless MRML probe and backend benchmarks. The next live run should click "Chấm đường viền trên IOS" on `real_lower` and `real_upper`, place at least 3 points, run the undercut measurement, then "Xóa đường viền".

**P3-1 — Only control points are checked, not the segments between them.** Rim edges can cross a concave bay while every vertex is on the mesh. My U-probe polygon `(1,8)…(8.5,8)` passes even though its top edge crosses the bay. The footprint is built from straight chords between control points, not from the geodesic curve. Densifying the edges, or checking segments, would close this.

**P3-2 — `_clear_rim` leaves an empty owned `IVN_GuideFootprint` node in the scene.** Each draw/clear cycle adds another, and `_reset` only clears the Python list. They are not saved with the scene, but they accumulate during a session.

**P3-3 — Dead or loose state.** `_insertion_key` is set in three places but never read. `_is_owned_rim_node` looks up `_suggestion_node`, which is never assigned. `assert_rim_within_cropped_mesh` silently truncates fractional face indices with `astype(int64)`; upstream faces are integers, so this has no effect today.

**P3-4 — The C-stop message can push the compact drill status past the S3-UX-12 ≤4-line limit.** The PASS/FAIL compact status is already 4 lines, and "Kit không dùng cữ C-stop rời" is appended as a 5th.

**P3-5 — The irrigation `max()` ignores NaN depending on position.** `max([5, nan])` returns 5 but `max([nan, 5])` returns NaN, which the later `isfinite` check catches. A non-finite tip depth in a later step is therefore silently ignored rather than failing closed. Inputs are upstream-validated today, so this is very unlikely to occur.

**Recommendation:** merge, and open follow-up WPs for P2-1 (crop the ROI to cover the custom rim) and P2-2 (Live Run #19 with the draw-rim path). The P3s can go into the next UX polish WP.