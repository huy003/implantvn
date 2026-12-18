# AUDIT — Wave 24-A `#196 FAST-SLEEVE-FIT-QC` + `#195 P3-2` (Step 5, independent cross-vendor)

- **Audited SHA:** `7b7640fa` (branch `team/WAVE24-FAST-SLEEVE-QC`; worktree `AUDIT-WAVE24-196` checked out at this commit)
- **Base `main` SHA:** `730ad7d5`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x
- **Date:** 2026-12-19
- **Reference:** Opus Step 2 review `wave24_opus_review.md` (A-1..A-11, T-1..T-5)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 1 | P3: 3**

I found no correctness defect. In every probe, the accelerated engine returned the same status, the same failure reasons and the same metrics as the **actual pre-change `main@730ad7d5` engine** (max metric difference 8.9e-16 mm). Opus A-1 (post-hoc certificate plus full fallback) and A-11 (parent-chain symlink walk) are implemented as specified. The one P2 is an evidence gap: I could not reproduce the claimed 30× speed-up.

---

## 1. SHA and diff hygiene

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `7b7640fa` ✅ |
| `git diff --stat 730ad7d5..HEAD` | 3 files only: `ivn/sleeve_fit_qc.py` (+3153/−376), `slicer/ImplantVN/ImplantVNLib/logic/guide_sleeve_qc_step.py` (+55), `tests/test_v2_196_fast_sleeve_fit_qc.py` (+681, new) ✅ |
| `tests/contracts/` edits | 0 ✅ |
| New public API | None. All new functions are `_`-private (`_tri_2d_aabb_lb`, `_continuous_min_bore_radius_with_lb`, `_slice_slab_shared_compact`, `_slice_plane_polar_analysis_legacy`, `_build_z_events_for_faces`, …). `_evaluate_bore_and_wall_geometry` gains only private keyword-only options `_z_event_prune` and `_stats`. The signature of `evaluate_guide_sleeve_bore_fit_qc` is unchanged ✅ |
| Py3.9 AST (`ast.parse(..., feature_version=(3,9))`) | Clean on all 3 files ✅ |
| Working tree | Clean (`git status --short` is empty); nothing committed by the auditor ✅ |

## 2. Geometric soundness (`ivn/sleeve_fit_qc.py`)

- **R_event is spec-only (T-1 adopted; A-2 therefore moot)** — `ivn/sleeve_fit_qc.py:3986-3990`.
  - Formula: `R_event = (r_outer + max_clr) + 2·max(2·w_min, r_outer) + 1.0`.
  - No pilot slices remain, so there is no pilot `axis_blocked` short-circuit.
- **Pruning affects only Z-event generation** — `:3991-3997`.
  - Faces are pruned by `r_aabb_lb <= r_event`.
  - `r_aabb_lb` is the 2-D AABB lower bound of the **unclipped** triangle (`:1484-1490`). That AABB contains the clipped polygon, so the bound is conservative: it can keep extra faces but never drops a relevant one.
  - Slicing always uses the full `overlap_ids` active set (incremental sweep at `:4007-4071`). Slice geometry is never pruned ✅.
- **Post-hoc certificate (A-1)** — `:4454-4484`.
  - The pruned result is accepted only if all of these hold:
    - `not sweep_axis_blocked`
    - `final_min_r` is finite
    - `min_first_inward_r` is finite
    - `any_enclosed_sector`
    - `isfinite(sweep_wall_min)`
    - `R_event − cap > w + 0.5`
    - `R_event − cap > w_min + 0.5`
    - `not wall_unverifiable_in_bore`
  - Otherwise the sweep re-runs on the full legacy Z-events, with `allow_micro_end_reuse=False`.
  - This condition is stricter than A-1 requires: it also falls back on axis-blocked, no-enclosure and non-finite results ✅.
- **A-9** — `_continuous_min_bore_radius_with_lb` (`:1514-1606`).
  - The vertex upper bound is used only for pruning, with `(1+1e-12)` slack.
  - The returned value comes from the unchanged scalar clip loop ✅.
- **A-5(e)/(g)** — `_slice_slab_shared_compact` (`:2280-2330`).
  - It returns `None` (per-height or legacy path) on duplicate start keys, unmatched chains, open loops or `n_v >= 2**31` ✅.
- **Solid-axis guard** — the independent winding-number axis probe (`:3929-3933`) runs before any pruning. Undrilled solids return `BORE_INTERFERENCE` on both paths ✅.

## 3. `#195 P3-2` hardening (`guide_sleeve_qc_step.py`)

- `_assert_no_symlink_chain` (`:1326`) runs before `lstat`, `resolve` and `os.open` (`:1356`).
- **Relative paths:** the lexical walk keeps `..` prefixes and checks every non-`..` prefix.
- **Absolute and cwd-anchored paths:** the walk starts at `anchor/parts[1]` and never `lstat`s the anchor itself, so Windows drive roots and UNC paths are safe (A-11) ✅.
- `_check_no_symlink_node` (`:1308`) checks four things:
  - `is_symlink`;
  - `os.path.isjunction`, when available;
  - `S_ISLNK` on `lstat`;
  - reparse tags `0xA000000C` and `0xA0000003`.
- The darwin exemption applies only to the exact paths `/var`, `/tmp` and `/etc` (`:1303`) ✅.
- The leaf is opened with `O_NOFOLLOW` (`:1383`).
- `fstat` must report a regular file ≤ 65536 bytes (`:1388`), and the read is bounded ✅.
- All errors are static ASCII strings raised `from None` ✅.

## 4. Independent runtime verification

### 4.1 pytest

- Interpreter: `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv` (Python 3.14). The worktree has no `.venv`.
- `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` were set as briefed.
- Command:
  ```
  python -m pytest -o addopts="" -q tests/test_v2_196_fast_sleeve_fit_qc.py tests/test_v2_107*.py tests/test_v2_195_wire_guide_sleeve_qc.py
  → 155 passed in 595.39s (0 failed, 0 skipped)
  ```
- The machine was shared with several concurrent pytest and agent sessions, so the wall-clock time is inflated.

### 4.2 Differential probes against the real pre-change engine

**Method.**
- The oracle is `git show 730ad7d5:ivn/sleeve_fit_qc.py`, loaded as a separate module.
- I deliberately did not use `_z_event_prune=False` as the oracle, because that is still the new code path (see P3-1).
- Both engines ran on identical meshes and specs with `check_self_intersections=False`.
- Pass criterion: identical `status` and `failure_reasons`, identical `None` pattern, and all 8 metric fields within ≤ 1e-6.
- Scripts were kept outside the repo, in `/tmp/aud196/`.

**Result: 29 / 29 match.** On arch meshes the new engine took 0.4–0.8 s against 2.7–5.7 s for the old one, a 5–8× speed-up.

| Probe | new = old status | max Δ metric | pruned? | fallback? |
|---|---|---|---|---|
| PASS ring 64 (collar only) | PASS | 4.4e-16 | no (ev==ov) | – |
| Arch-merged PASS (96×24) | PASS | 8.9e-16 | yes | no |
| Arch + 0.05 mm inner burr (single vertex) | FAIL BORE_INTERFERENCE | 0 | yes | no |
| Arch + 1.45 mm outer dent (single vertex) | FAIL SURROUNDING_WALL_THIN | 8.9e-16 | yes | no |
| Arch buccal wall 1.49 / 1.51 mm (threshold straddle) | FAIL WALL_THIN / PASS | 4.4e-16 | yes | no |
| Arch oversized bore r=2.65 (clearance 0.15 > 0.12) | FAIL BORE_OVERSIZED_CLEARANCE | 0 | yes | no |
| 0.1 mm slotted C-ring + distant box | FAIL BORE_INCOMPLETE_ENCLOSURE | 4.0e-13 | yes | no |
| Oversized collar r_in=8 + distant box (certificate trigger) | FAIL BORE_OVERSIZED_CLEARANCE | 8.9e-16 | yes | **yes** ✅ |
| Undrilled solid cylinder + distant box | FAIL BORE_INTERFERENCE + SLEEVE_UNVERIFIABLE | 0 | – | – |
| Collar 0.05 mm off-grid burr (z=1.42) | FAIL BORE_INTERFERENCE | 4.4e-16 | no | – |
| Arch thin dent 1.48 mm inside a 0.003 mm micro-slab (targets the micro-end-reuse path) | FAIL SURROUNDING_WALL_THIN | 8.9e-16 | yes | no |
| SE(3) R=xyz(17°,−23°,41°), T=(1000,−1000,1000) on arch PASS / burr / thin dent | PASS / FAIL / FAIL | 0 | yes | no |
| Arch open mesh (one face dropped) | FAIL MESH_TOPOLOGY_INVALID | 0 | – | – |
| Arch + non-manifold pinch vertex (welded far tetra) | FAIL MESH_TOPOLOGY_INVALID | 0 | – | – |
| Inverted-box internal void (near and far) | FAIL MESH_TOPOLOGY_INVALID on both engines (rejected by the topology gate) | 0 | – | – |
| **Random fuzz, 10 seeds:** arch mesh, 21–33 random z-layers plus a 0.002/0.0035 mm micro-layer triple, ±0.04 mm inner and ±0.08 mm outer jitter, arch extent 15–35 mm | Mix of PASS, BORE_INTERFERENCE, OVERSIZED and WALL_THIN; all identical | ≤ 4.4e-16 | yes | no |

**Coverage by defect class:**
- **Missed defects:** none. No false PASS, and no missed burr, slot, thin wall, oversized bore or non-manifold mesh.
- **SE(3):** invariance at 1000 mm translation plus rotation is confirmed against the old engine.
- **Symlink probe:** 10 cases, with a `CANARYDIR_` canary in the temp path.
  - **Accepted:** the direct path, and the unresolved `/var/...` macOS alias.
  - **Rejected:** parent-dir symlink, nested-dir symlink, leaf symlink, relative parent symlink, relative and absolute `..` through a symlink, missing path, and a directory.
  - Every message is static. No message echoes the canary or the path, and `__cause__` is `None` in all cases ✅.

### 4.3 Speed claim (`59.65 s → 1.985 s`, 30×)

- This host has **no VTK** in the venv, so `run_guide_pipeline` falls back to numpy SDF plus `marching_tets` (65,148 faces at 0.38 mm).
- On that mesh the new end-to-end `evaluate_guide_result_sleeve_qc` took **9.90 s** (PASS).
- My attempt to time the old engine on the same mesh was killed (exit 137) before it finished, under heavy host contention. The Lead told me not to retry.
- The in-repo gate (`test_v2_196:571-578`) asserts ≤ 3.0 s only when faces ≤ 25k (the VTK path), and ≤ 20 s otherwise. That gate passed.

---

## 5. Findings

### P2-1 — The 30× / 1.985 s speed figure is not independently reproduced, and real-arch evidence (A-10) is absent
- **Where:**
  - `tests/test_v2_196_fast_sleeve_fit_qc.py:566-578`
  - commit message `7b7640fa`
- **What:**
  - The `59.65 s → 1.985 s` figure appears nowhere in the diff, and no evidence file is attached.
  - In this audit (headless, no VTK, contended host) I measured 5–8× on synthetic arches, and 9.9 s for the new engine on the 65k-face voxel guide.
  - Opus A-10 required a PythonSlicer UTF-8 evidence run on `real_lower` / `real_upper` at 0.38 mm and 0.23 mm. That run is not part of this WP.
- **Impact:** Performance claim only; correctness is unaffected.
- **Required before claiming 30× or unlocking `#195 B-11`:** a committed PythonSlicer evidence artifact with machine, date, face count, `_stats` counters, and old vs new wall-time.

### P3-1 — `_z_event_prune=False` is not a true legacy oracle
- **Where:** `ivn/sleeve_fit_qc.py:4449`, `:4483`, `:4140`
- **What:**
  - The flag turns off both Z-event pruning and micro-end-reuse, but it still runs the new vectorized slice and wall code.
  - The in-repo parity tests (`_compare_fast_vs_legacy_geom`) therefore compare new code against new code.
  - The only true legacy comparison in-repo is `_slice_plane_polar_analysis_legacy`, and it covers one slice.
- **Mitigation:** my differential run against the real `730ad7d5` engine (§4.2) closes this for the probed classes.
- **Suggestion:** a follow-up test that loads the frozen `main` engine as the oracle.

### P3-2 — Micro-end-reuse is an extra heuristic outside the A-1..A-11 proof
- **Where:** `ivn/sleeve_fit_qc.py:2448-2491`, `:3415-3423`, `:4140-4152`
- **What:**
  - When the closed inner bore loop is identical at all three heights and the collar endpoints shift ≤ 0.01 mm, or `dz ≤ 0.004`, the end slices skip polar analysis and radial-wall sampling.
  - They then rely on the mid slice plus the Stage-4 3D wall.
  - The fallback path disables it.
- **Probe result:** I targeted it with the micro-slab thin dent and with micro-layer fuzz. Parity was exact.
- **Risk:** the wall difference this could introduce is bounded by about 0.01 mm × slope, and Stage 4 covers it, so I rate it a documentation gap. It should be stated in the module docstring and in the Lead's DECISIONS entry.

### P3-3 — Preset loader: misleading code for a missing path, and no dev/ino binding between `lstat` and `fstat`
- **Where:** `slicer/ImplantVN/ImplantVNLib/logic/guide_sleeve_qc_step.py:1321`, `:1341`, `:1383-1388`
- **What:**
  - A nonexistent path, or a parent that cannot be stat'd, now raises `"symlink preset path rejected"` instead of an "unreadable" code. It is still zero-echo and fails closed, but the diagnostic is misleading.
  - No `(st_dev, st_ino)` equality check ties the walked and `lstat`'d file to the opened `fd`. That leaves a narrow local TOCTOU window on the parent directories.
  - The leaf is still protected by `O_NOFOLLOW` and `fstat S_ISREG`.
- **Status:** non-blocking. The Wave 26 adapter pattern already adds the dev/ino check, and this loader can adopt it later.

## 6. Pass/fail reasoning

| Criterion | Result |
|---|---|
| P0 / P1 findings | 0 / 0 |
| Tests | 155/155 pass, 0 skipped |
| Diff scope | Clean |
| Contract tests | Untouched |
| API | Private-only additions |
| Py3.9 AST | Clean |
| Clinical-safety parity | 29/29 independent probes match the frozen pre-change engine bit-closely (≤ 4e-13 mm), across burr, slot, thin-wall, oversized, solid-axis, open, non-manifold, SE(3) and random-fuzz geometries |
| Certificate fallback | Fires when expected |
| Symlink hardening | Rejects every parent-chain escape with zero-echo errors |

**→ VERDICT: PASS.** The Lead should still record P2-1 (the speed claim must not be cited as 30× until PythonSlicer real-arch evidence is attached) and P3-1..P3-3 as follow-ups. This audit does not constitute clinical acceptance.
