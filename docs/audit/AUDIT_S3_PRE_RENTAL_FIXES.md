**VERDICT: PASS** for `S3-PRE-RENTAL-FIXES` at `2ffbd4c7` (base `30fe1d2a`). Counts: **P0 = 0 / P1 = 0 / P2 = 0 / P3 = 4**.

I didn't change anything in the repository: `HEAD` is still `2ffbd4c7`, and `git status` shows only the untracked `outputs/agent_mailbox/to_claude/S3-PRE-RENTAL-FIXES_DONE.md`, which was already there. All my `/tmp` probe files and build output are deleted.

**Verification tier:** tests pass on the Mac `.venv` and in Rosetta `PythonSlicer 3.9.10` (UTF-8), both including `real_lower`/`real_upper`. Nothing has been run on Windows (UNVERIFIED_ON_WINDOWS), and there is no clinical acceptance.

### Lock-by-lock table
| Lock | Result | Evidence |
|---|---|---|
| Scope | PASS | `git diff 30fe1d2a..HEAD --name-only` lists exactly the 7 authorised files. Nothing in `ivn/*`, `tests/contracts/*`, `scripts/win_doctor_agent/*`, `requirements.txt` or `docs/qa/*`. |
| LOCK 1 | PASS | `build_windows_native_dlls.py:189-196` lists all 6 `ivn_bvh_*` symbols. The runbook gets one rebuild line (`RUNBOOK_WINDOWS_FRIEND_TEST_VI.md:19`). `--host-verify` returns OK (darwin-clang). A stale 3-symbol DLL is rejected (new test). |
| LOCK 2 | PASS | `measure_pose_insertion` (L2107) and `run_pose_with_options` (L2413) call the shared `_closed_for_options` (L1856) only when `edited_rim` is set; the `None` path is unchanged. Multi-site, inspection windows, wrong direction and degenerate, self-intersecting or self-touching rims are all rejected, and the rim is not modified. Default direction is strictly `-occlusal_up` (L1900). |
| LOCK 3 | PASS | Step A at L1907 checks the raw mesh; Step B at L1451 checks the clipped mesh before any patch faces exist. The spy test confirms Step B runs before artificial faces are added. |
| LOCK 4 | PASS | My edge audit found 0 T-junctions and a correctly oriented closed surface. Both `_validate_closed` and `selfint(query=new)` must return 0. Laplace smoothing starts at 0. |
| LOCK 5 | PASS | Face labels are 1 = pinhole patch, 2 = wall, 3 = curtain, 4 = bottom cap. The support-zone check (L1366) rejects a curtain 1.0 mm from the rim and accepts one 4.0 mm away (shell is 3.1 mm). `lat_buf = 3.5` is skipped as specified (L1575). |
| LOCK 6 | PASS | `CUSTOM_RIM_MAX_PINHOLE_DIAM_MM = 2.0`, labelled `ESTIMATED`, using exact pairwise 3D distance. At the boundary: 1.99 mm is patched (both inside and outside the support zone); 2.01 mm inside → `HARD_STOP`; 2.01 mm outside → every `lat_buf` is retried, then fail-closed. |
| LOCK 7 | PASS | Pinholes are patched before the `_has_pinch` check (L1526 → L1547). A pinch inside the support zone is a `HARD_STOP`. Outside it, the vertex is split with exactly 0.0 mm offset and never re-welded. |
| Nit 3 | PASS | `mesh_selfint` returns 0 on the 0.0 mm split vertices on every backend: numpy, bvh, cpp, auto, and `vtk` (in PythonSlicer), with `check_patch` on and off, full and with `query`. |
| LOCK 8 | PASS | Coverage runs over all N edges including N-1 → 0; segments parallel to a triangle edge (`|Δw| < 1e-15`) use the constant-value branch. Rejects bool/float faces, NaN/Inf, bool axis and zero axis. U-bay chords and a 1e-3 mm crack are rejected. The ±1e-6 tolerance band behaves as specified. |
| LOCK 9 | PASS | `guide_export_panel.py:1471-1514` and `3208-3227` follow the exact 5-step teardown, keep foreign nodes, and clear `_insertion_key` and `_suggestion_node`. Merging with current `main` (`fa91deba`, which includes S3-UX-14) is textually clean. |
| LOCK 10 | PASS | `drill_protocol_panel.py:1076-1095`: at most 4 lines, otherwise the note is appended to the last line, and it always goes into the `toolTip`. |
| LOCK 11 | PASS | Every step is validated before `max()`. My 15 probe cases all behaved correctly: `bevel = 0.0` passes; `-0.1`, `[5.0, nan]`, bool, `np.bool_`, `tip ≤ 0`, Inf and str are rejected; `None` falls back to the labelled default. |
| Nit 1 | PASS | Line numbers were checked against the actual code. |
| Nit 2 | PASS | Self-intersecting rims are rejected without modifying the rim. |
| Nit 4 | PASS | The `edited_rim=None` comparison is bit-exact on the same machine and backend. |

### Tests and probes
- **`.venv` pytest:** 5 files, **207/207 passed**, 0 skipped. The real-case test ran.
- **PythonSlicer 3.9.10 (Rosetta):** `pkg_3` + `pkg_4` + `ux_13`, **103/103 passed**. The first run had 2 failures from my environment: with `env -i`, the CLT `clang++` couldn't find `<algorithm>`. Setting `SDKROOT` fixed it, so this is not a code problem.
- **Static checks:** `--host-verify` OK; `check_portability` 0 violations; `check_windows_readiness --strict` 0 findings across 379 files; `check_wp_gate --wp S3-PRE-RENTAL-FIXES --base main` OK; Python 3.9 `ast.parse` passes on all 6 Python files.
- **Merge with current `main` (`fa91deba`):** `merge-tree` reports no conflict. On the merged tree, `ux_13` + `ux_14` + `pkg_3` + `v2_43` + `cat_5` gave 157 passed, 1 skipped (not looked into), 1 failed. The failure is a test that runs `git ls-files`; it fails only because my `git archive` copy is not a git repo.
- **My own probes:** 67 checks.
  - Analytic volume on a cubic surface with an asymmetric box: relative error 4.5e-5. On a plane the volume is exact.
  - Pinhole threshold at 1.99 / 2.01 mm.
  - Coverage, wrap-around and constant-`w` branch probes.
  - Bowtie split across all backends.
  - Irrigation edge cases.
  - Real cases with independent rims: `real_upper` with 6 mm and 7 mm rims measures `ESTIMATED` / passed, and the STL export is closed with `selfint 0`.
  - Of the 67, one did not match what I expected: NaN insertion direction (P3-4).

### P3 findings (none block merge)
1. **P3 – the real-case test doesn't export the 5 mm rim (`tests/test_s3_ux_13_interactive_guide_3d.py:1120-1145`).** The step-4 checklist (LOCK 13) asks for 5 mm and 8 mm on both measurement and STL export; the test only exports 8 mm. In my probe, `real_lower` export with a 5 mm and a 6 mm rim fails closed at the guide-body stage ("vỏ máng rỗng sau khi mở hình thái…" and "thân mỏng hơn thickness 2.30 < 3.0 mm"). That's probably physically expected, since a 5 mm rim is about the size of the sleeve. But the checklist item as written isn't met: either record it as infeasible or add a test asserting it fails closed.
2. **P3 – the closure only counts self-intersections on added faces (`guide_export_step.py:1785`).** This follows LOCK 4. On `real_upper`, the closed mesh has χ = -4/-2 and 17/10 intersecting pairs, all inside the original scan. The final STL has 0, but `report["n_self_intersections_added"] = 0` could be read as "the whole mesh is clean". Worth adding a scan self-intersection count to provenance.
3. **P3 – fallback node removal (`guide_export_panel.py:1488-1499`).** When `node.GetScene()` is `None` (node already out of the scene), it still calls `slicer.mrmlScene.RemoveNode(node)`. It's probably harmless, but it should skip removal when the node has no scene.
4. **P3 – NaN insertion direction raises `InsertionError`, not `GuidePipelineError` (`guide_export_step.py:1895`, via `checked_direction`).** The old path did the same, so it isn't a regression, and it still fails closed.

---

That tip was already applied. I re-ran the real-case probe with `IVN_BVH_LIB`, `IVN_SELFINT_LIB` and `IVN_GUIDE_VOX_LIB` pointing at the prebuilt universal2 dylibs. Each STL export then took about 5–6 s.

**The verdict is final: VERDICT: PASS, P0 = 0 / P1 = 0 / P2 = 0 / P3 = 4**, for `S3-PRE-RENTAL-FIXES` at `2ffbd4c7`. The lock table, test counts and the four P3 findings are in my previous message.

- **Real-case probe results:**
  - **`real_upper`, 6 mm and 7 mm rims:** both pass measurement (`ESTIMATED`). Both STL exports are closed and have 0 self-intersections.
  - **`real_lower`, 5 mm and 6 mm rims:** both stop safely at the guide-body stage, before any STL is written. This is finding P3-1.
- **Repo state:** nothing in the worktree changed. `HEAD` is still `2ffbd4c7`, and the only untracked file is the `_DONE.md` mailbox file that was already there.
- **Cleanup:** I deleted all my `/tmp` files: the probe scripts, the native build output and the merged-tree copy.
