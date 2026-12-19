# AUDIT — S3-UX-9 (R1–R7 live-GUI polish, Run #5–#12)

- **Auditor:** Claude Opus 5.5 (High) — independent Step 5, a different session from the implementer
- **Tree:** `AUDIT-S3-UX-9 @ 793c7b67`, base `0c203a72` (Merge #119)
- **Date:** 2026-12-20
- **Verdict:** **PASS** — **P0 0 · P1 0 · P2 1 · P3 5**

## 1. Scope checked
- `git diff 0c203a72..HEAD`: 26 files (+4765/−313). **There are 0 edits to `tests/contracts/*`.**
- Six existing tests were edited to match deliberate relabels or behaviour changes: `test_hotfix_live_gui_doctor_qa.py`, `test_s3_ux_8_run4_p1_layout_viet_labels.py`, `test_v2_201_wire_primary_stability_loading_qc.py`, `test_v2_71_…_p2.py`, `slicer/…/test_prosthetic_step.py` and `slicer/…/test_reslice_measure_step.py`. None of these edits relaxes a fail-closed or approval assertion. `test_prosthetic_step.py` still asserts `review_status == "draft"`, plus the `ESTIMATED`, `RESEARCH ONLY` and `bác sĩ` tags.

## 2. Verification run (by the auditor, on this tree)
| Check | Result |
|---|---|
| `.venv` pytest (`-o addopts=""`, serial) on the 12 files listed in the brief | **339 passed, 3 skipped**, 94.5 s |
| Rosetta `PythonSlicer 3.9.10 x86_64` pytest (uv-archive PYTHONPATH) on the 7 files listed in the brief | **198 passed**, 1 warning (Slicer `imp` DeprecationWarning), 49.1 s |
| `check_wp_gate.py --wp S3-UX-9` | OK |
| `check_windows_readiness.py --strict` | 371 files, 0 findings |
| `check_portability.py` | 0 violations |
| Analytical probe of `footprint_with_levels` `h_apical` (synthetic flat plateau, cap=0, shell=2, margin=1; h_occ ∈ {1,2,3,5,8}) | Output equals the closed form at every point. New value ≤ old value. Floor `cap−0.2·shell` holds. `ext ≥ shell`. For h_occ=3 the apical plane moves from 2.0 to 1.0 (more of the neighbouring teeth is hugged). |
| Run #12 telemetry (`live_run12_793c7b67/telemetry.json`) | `git_sha=793c7b67`, Slicer 5.8.1, `slicer_gui_real_samples_full`, `dry_run=false`, cases `real_lower`/`real_upper`. Qt/VTK/traceback/modal counters are all 0. 0 freeze alerts. PHI/F06 audit: 259 strings, 0 violations. `overall_passed=true`. |
| Blind Vision report | `PASS`, mean 4.2/5, 0 P0 / 0 P1 / 4 P2. Cross-checked against the telemetry statuses: lateral sinus `BLOCKED`/`UNKNOWN`, stability `PASS` only from clinician-entered values, `Duyệt 0/9` after draft export. |

## 3. Safety and governance findings
- **ReviewGraph and CS-2 lock:** added lines contain no approve, `review_status=` or gate-unlock mutations. The drill-protocol path keeps the `clinician` and `is_intake_blocked is not False` guard. It was only re-indented inside the new busy wrapper. The V2-166 governance suite passes.
- **Labels:** the strings `ESTIMATED`, `draft_ai`, `requires_doctor_confirmation`, `Không dùng điều trị` and `chưa duyệt` are all kept. The bridge preview still requires `status == "ESTIMATED"` and `requires_doctor_confirmation`. The F06 GV/ISQ/torque disclaimers are covered by passing tests and by the Run #12 F06 audit.
- **`ivn/guide_pipeline.py` (3 lines):** the change can only lower `h_apical`, and the existing lower clamp is kept. The thickness, manifold, genus and self-intersection gates in `_export`/CAD are not touched (probe above).
- **`_candidate_arch_site_params`:** it uses `dataclasses.replace` on a fresh `default_arch_site_params()` (`ArchSiteParams` is `frozen=True`), so the global defaults are never mutated. The retry only catches `GuidePipelineError`/`GuideError`. Every candidate runs the full gate set, and the last candidate re-raises. `site_params` is recorded in the metadata on both CAD paths. Manual-rim, multi-sleeve and window cases are pinned to the defaults.
- **Atomic `publish=True` handling:** each attempt goes to `.ivn-span-*/attempt_i` in the same parent directory. `_export` still stages internally. The result is then moved (a rename on the same filesystem) into `output_dir`, with an exists/symlink refusal first. `stl_path`/`metadata_path` are rewritten, and `stamp_secondary_implants_unapproved` follows the rewritten path. The temporary root is cleaned up on any exception.
- **`_snap_arch_site_to_bone`:** this lives only in the e2e harness (`scripts/slicer_e2e_real_chain.py`) and is not product code.
- **`_check_pose_bone_envelope`:** a read-only warning that returns `None` when data is missing. It does not mutate session, ReviewGraph or gates.
- **`reslice.py`:** the maxilla branch keeps det=+1 and the X axis (no mirroring), and `assert_rigid` is still enforced downstream.
- **Bare excepts:** zero bare `except Exception: pass` were added to the listed UI modules. See P3-1 for the one in a logic module.

## 4. Findings
**P2-1 — preview and export can use different footprint spans** (`ui/guide_export_panel.py` `_run_cad`, the `candidates` loop). Preview (coarse spacing) and publish (fine spacing) each choose their own candidate span independently. If 16/8.5 passes at preview spacing but fails at fine spacing, the exported guide silently uses a narrower span than the one the doctor saw. All gates still hold for the exported guide, and `site_params` is recorded in the metadata. *Fix:* pin publish to the candidate the preview chose, and show the chosen span in the status text.

**P3-1** — `logic/guide_export_step.py` `publish_undercut_heatmap_node` adds an `except Exception: pass` (it has a `noqa`) and calls the process-global static `vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()`, which affects every mapper. *Fix:* log at debug level, and use the per-mapper `SetRelativeCoincidentTopology*` instead.

**P3-2** — the comment at `ivn/guide_pipeline.py:2561` says "giữ tối thiểu apical_margin_mm trên nắp", but `min()` caps the value *at most* `apical_margin_mm` above the cap. The comment wording needs fixing.

**P3-3** — the 0.35 centerline-occupancy threshold (`_BONE_ENVELOPE_MIN_OCCUPANCY`, `implant_edit.py:187`) and the snap parameters have no `ivn_default` source label. They are UX-only, not gates.

**P3-4** — the UI provenance text was renamed from "…BSR" to "ngưỡng tham khảo kỹ thuật", and the tests were updated to assert that `BSR` is absent. The internal-estimate vs technical-reference distinction is still visible, and the data-level `preset_source` is untouched. This needs Owner confirmation that hiding the vendor name in the doctor UI is intended.

**P3-5** — a PASS verdict on an estimated or real L8 pose now uses the teal `_DRAFT_PASS_STYLE` instead of amber. It remains visually distinct from the definitive green PASS, and the source tag (`[MỐC L8]`/`[ĐỀ XUẤT AI]`) is kept. This is acceptable, but noted as a semantic change.

## 5. Verification tier
Synthetic tests plus PythonSlicer 3.9.10 (Rosetta) unit tests: re-run by the auditor. Live Slicer 5.8.1 GUI on `real_lower`/`real_upper` (darwin): **evidence from Run #12 only, not re-run by the auditor**. Windows: static checks only. Clinical acceptance: **not done**; `ReviewGraph == approved` remains the final gate.
