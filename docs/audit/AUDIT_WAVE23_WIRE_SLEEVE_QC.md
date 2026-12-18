# AUDIT — Wave 23 Slice B (#195 WIRE-GUIDE-SLEEVE-QC)

- Target Commit SHA: 97bd3d8f73c5fbe3efb5ef9065e1a376644e5185
- Base Main SHA: 90b0e8ce
- Auditor: Claude Opus 5.5 High (max5x)
- Implementer: Gemini 4 Neon High (`gultra3`). This audit is cross-vendor and from a separate session.
- Date: 2026-12-19
- VERDICT: PASS
- Findings Summary: P0=0, P1=0, P2=1, P3=3

## Scope checked

`git diff main..HEAD` touches exactly 4 files: the preset JSON, `guide_sleeve_qc_step.py`, `guide_export_panel.py` and `tests/test_v2_195_wire_guide_sleeve_qc.py`. `tests/contracts/` has 0 changes. I read the whole diff line by line and checked it against the Step 2 baseline (`wave23_opus_review.md`: B-1..B-11, T-2, T-4, T-5). I also cross-read the upstream sources: `ivn/guide_body.py` (`SleeveSeatSpec`, `seat_spec_bsr`, the plain-bore carve, `params["seats"]`), `ivn/guide.py` (`SleeveSpec.total_height_mm`, `place_sleeve`), `ivn/guide_pipeline.py` (`sleeve_input_for_pose`, `preview_only`) and `chairside_export.Package.publish`.

## Evidence run by this auditor

| Check | Result |
|---|---|
| `pytest tests/test_v2_195_wire_guide_sleeve_qc.py -k "not test_real_built_stepped_and_plain and not test_multi_sleeve"` (.venv py3.14, UTF-8) | **30 passed, 2 deselected, 2.78 s** |
| Panel regression suites (v2_107, a1127_28, v2_60, v2_166, v214) | My run hit my 500 s shell timeout at about 4% with **0 failures** so far, so it is **not reproduced independently**. I rely on Lead's 238/238 PASS and Lead's PythonSlicer PASS of `test_real_built_stepped_and_plain_guides_end_to_end_pass`. |
| Standalone `spec_from_file_location` load of `guide_sleeve_qc_step.py` | OK, `pydicom` not imported, no relative imports |
| Default preset path (`parents[4]`) `.is_file()` and load | OK, `preset_source=ivn_estimated` |
| Real `SleeveGeometrySpec` built from the `export` and `preview` profiles | Both OK (min clearance 0.0) |
| Loader adversarial probes: `bool` numeric, `"false"` string bool, negative clearance, extra top-level key, bad `preset_source`, PHI phone/name in disclaimer, bidi U+202E, duplicate key, `NaN`, symlink file | **All rejected**, each with a static zero-echo message |
| Adapter adversarial probes: `preview_only="false"`, `spacing_mm=0`, `bore_gap_mm<0` / missing, `axis_lps` zero / non-unit, `height_mm` NaN / `True`, `n_sleeves` count mismatch, seat object `None` vs metadata dict | **All rejected** fail-closed with `GuideSleeveQCError` (static text) |
| Py3.9 AST (`feature_version=(3,9)`) on all 3 Python files | Clean |
| `json.dumps` in `guide_export_panel.py` without `allow_nan=False` | None |

## Checklist verdicts

- **B-1: PASS.** `Path(__file__).resolve().parents[4]/"config"/"presets"/"guide_sleeve_fit_qc_ivn.json"`. The file exists.
- **B-2: PASS.** Both profiles have `min_radial_fit_clearance_mm = 0.0`. The nominal `0.5·bore_gap = 0.10` falls in `[0, 0.45]` (export) and `[0, 0.65]` (preview). Real spec construction succeeds for both.
- **B-3 / B-4: PASS.**
  - Sleeves come from `metadata["sleeves"][i]["sleeve"]` plus `axis_lps`, `platform_lps` and `bottom_center_lps`.
  - Seats come from `result.guide.seats[i]`. Each is cross-checked against `metadata["guide_parameters"]["seats"][i]`: exact key set, opening_side string equality, and diameters/shoulder within 1e-12.
  - The code checks `len(seats_guide) == len(seats_gp) == len(sleeves) == n_sleeves`, and `n_sleeves` must be a plain `int` (`bool` is rejected).
  - `preview_only` uses a strict `type(...) is bool` check, so the string `"false"` trap is closed.
- **B-5 / T-4: PASS.**
  - The status line, `disclaimer_vi`, docstrings and `fit_reference_semantic="cad_lip_envelope_estimated"` all say "độ khít hốc so với thiết kế CAD (đường bao vành lip)", ESTIMATED, and "KHÔNG khẳng định độ khít thân sleeve kim loại".
  - Stepped seat: `outer_ref = seat_d − g` and `inner_ref = channel_d`.
  - Plain bore: `outer_ref = inner_d`, which matches the guide_body carve `inner+g`, so clearance = g/2. `inner_ref = 0.5·outer_ref`, which is used only for validation.
  - The knobs `min_nominal_ring_mm`, `plain_bore_inner_ratio` and `export_max_spacing_mm` were removed. The profile is chosen only from `preview_only`.
  - Axis/datum mapping: `u_cor = −axis`, `center = bottom + z0·u_cor`, `expected_offset = offset + z0` (with bottom = platform + offset·u_cor, so the projection is exact).
  - Slabs: coronal `[shoulder+trim, H−trim]`, apical `[trim, shoulder−trim]`. These match the `guide_body.py:1924-1929` convention.
- **B-6: PASS.**
  - Both workers call `evaluate_guide_result_sleeve_qc(..., review_graph=None)` through the static `_compute_sleeve_qc_worker`, which catches broad `Exception` and returns `("QC_UNAVAILABLE", None)` with zero echo.
  - The UI-thread `_apply_sleeve_fit_qc_outcome` runs `sleeve_bore_fit_diagnostics(qc_items, review_graph=session.gate.graph)`. The graph is used only when it is exactly a `ReviewGraph`, and the call is read-only.
  - In `_finish_preview` it runs only after the stale-input check, the clinic gate and `publish_mesh`. In `_finish_package` it runs only after `package.publish` (which runs `check()` twice).
  - Its own `try/except` falls back to the static `UNKNOWN (QC_UNAVAILABLE)` line, so a diagnostics failure cannot undo preview or package publication.
- **B-7: PASS.** Preview `check_self_intersections=false`, export `true`. `check_si = prof.check_self_intersections and idx == 0`, and the scope is reported as `"mesh_once"` / `"disabled"`.
- **B-8 / B-10 / T-2: PASS.**
  - Live QC runs only on the `_on_preview` and `start_package` worker paths.
  - `_export_from_pose` and the manual export path set `SLEEVE_QC_SYNC_STATIC_NOTE` and clear stale QC.
  - `_run_preview` is untouched, and `_run_preview_with_qc` calls `self._run_preview(*args)` through the instance.
  - `_unpack_worker_result` accepts a strict 2-tuple or a bare result.
  - Class-level defaults were added.
  - `result.metadata` and `metadata.json` are never written.
  - `_clear_sleeve_fit_qc()` is called from `_clear_preview()`, `_reset()`, the demo reset in `refresh()` and the package failure path.
- **B-9 / T-5: PASS**, with the P3-2 gap below.
  - Imports are only absolute `ivn.*`, stdlib and numpy, and `__all__` is extended.
  - The loader covers: symlink check plus `O_NOFOLLOW`, regular file, ≤ 65536 bytes (lstat, fstat and bounded read), `object_pairs_hook` duplicate rejection, `parse_constant` NaN/Infinity rejection, exact key sets, `type(v) in (int, float)`, the token regex, the source allow-list, and F06/PHI/control/bidi/non-Latin checks on `disclaimer_vi`.
  - No new class or `__init__` was added to the panel file.
- **B-11: PARTIAL, recorded honestly.**
  - Lead measured a synthetic 0.38 mm voxel stepped-seat guide (V=9,230 / F=18,460): `PASS` in 59.65 s.
  - Lead reports that `test_real_built_stepped_and_plain_guides_end_to_end_pass` passed in PythonSlicer.
  - A real `real_lower` / `real_upper` guide-mesh measurement of min/max clearance, wall and enclosure at export 0.23 mm is **still pending**. It is blocked on the runtime of Wave 24 #196 FAST-SLEEVE-FIT-QC. The preset thresholds therefore stay `ivn_estimated` / ESTIMATED / `requires_doctor_confirmation`.

## Findings

- **P2-1 (UX latency, already known and queued as Wave 24 #196).** QC runs inside the same future as the build (`_run_preview_with_qc`, `_run_package_with_qc`). As a result, the preview mesh and the package publication are both held back until QC finishes: about 60 s per sleeve at 0.38 mm, and unmeasured at 0.23 mm export, where self-intersection is also on for sleeve 0. The UI thread is not blocked, so this is not a correctness or safety defect. The cause is the existing bottleneck in `ivn/sleeve_fit_qc.py` (`_slice_plane_polar_analysis`).
  - Recommendation: in #196, either show the mesh before QC (a two-stage future) or meet a latency target for the export profile.
- **P3-1 (slab height uses `height_mm`, not `total_height_mm`).** The guide body carves the coronal socket up to `sleeve.total_height_mm` (`guide_body.py:1351`), while the adapter stops at `height_mm − trim`.
  - The real pipeline (`sleeve_input_for_pose`) builds `SleeveSpec` with `lip=None`, so the two heights are equal and there is no effect today.
  - With a lipped `SleeveSpec`, the evaluated slab becomes a conservative subset. If the shoulder is too close to `height_mm`, the result is UNKNOWN (fail-closed), never a false PASS.
- **P3-2 (parent-chain symlinks).** The loader rejects a symlinked preset *file*: `is_symlink`, `lstat` and `O_NOFOLLOW`. It does not walk the parent directories, so a symlinked ancestor directory is followed by `resolve()`. The default path is internal and fixed (the panel passes `None`), so this is not exploitable today, but it falls short of the "file + parent chain" wording in the checklist.
- **P3-3 (numeric duck-typing).** `_coerce_finite_scalar` accepts `int` subclasses (for example `IntEnum`) and NumPy scalars from metadata. `bool` and `np.bool_` are correctly rejected. This is harmless because values come from typed pipeline metadata.

## Residual risk (accepted, flagged)

- This QC measures carved-pocket conformance to the CAD lip envelope on a voxel-derived STL. It is not a physical metal-sleeve fit. `ESTIMATED` and `draft_ai` stay visible in every status line.
- There are 0 `ReviewGraph` mutations, and the final approval gate is unchanged.
- Thresholds are `ivn_estimated` until the real-guide measurement for B-11 is complete.
