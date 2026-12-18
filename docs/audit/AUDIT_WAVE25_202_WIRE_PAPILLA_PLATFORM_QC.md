# AUDIT — Wave 25 Slice 5 `#202 WIRE-PAPILLA-PLATFORM-QC` (V2-144 → Step 7 `MultiImplantPanel`)

- **Audited SHA:** `db6142a0` (branch `team/WAVE25-WIRE-PAPILLA`, checked out as `team/AUDIT-WAVE25-202`)
- **Base `main` SHA:** `90d4245e` (already includes `#205`)
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · gpro2 Claude pool (independent cross-ecosystem Step 5)
- **Date:** 2026-12-19
- **Reference:** `wave25_c2_opus_review.md` (`202-1..202-10`, `X-1`, `X-2`, Trims 2, 4, 5)
- **Verification level:** synthetic and analytic phantoms plus `.venv` pytest (Python 3.14.6, Py3.9 AST check). I did **not** run PythonSlicer myself. The real-arch numbers quoted below are the Lead's pre-verified smoke and are cited, not reproduced. Not clinically validated.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 2 | P3: 6**

The verdict is PASS because there are 0 P0 and 0 P1 findings. All clinical-honesty overrides (`202-1`, `202-2`, `202-6`, `202-9`) hold under adversarial probes: no probe produced a false `PASS`. The two P2 findings are UI and clinical-information issues. In both, the failure direction is conservative (a result is cleared, or the status is UNKNOWN instead of FAIL). Neither can show a wrong or "safe" result.

---

## 1. Findings

### P2-1 — Collapsing the drawer while papilla QC is running wipes the already-published primary Step-7 result
- **Where:** `slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py:512-528`, together with `_stop_timer_if_idle` (`:464-469`) and `_publish` (`:571-575`).
- **What happens:**
  - The timer now keeps ticking after the primary result is published, until papilla finishes. That is about 9.4 s on `real_lower` and 14.4 s on `real_upper`, and longer if a cancelled stale job is still occupying the single-worker `_PAPILLA_EXECUTOR`.
  - Every tick re-enters `_finish()`, whose first line is `if not self.active() ...: self.invalidate()`.
  - `active()` includes `not self.owner.multi_box.collapsed`. `ImplantEditPanel._refresh_multi` handles a collapse with only `show_drafts(False)` (`ui/implant_edit.py:299-302`); it deliberately keeps results.
- **Consequence:** if the user collapses the drawer inside this window, the primary report, status and preview node are cleared. Before this change, the timer stopped at publish, so this could not happen.
- **Why it matters:** this is a residual form of the coupling `202-3` was meant to remove (an optional QC job affecting the primary result).
- **Why only P2:** it fails safe. The result is cleared, never shown wrong.
- **Fix (Wave 26 or a follow-up):** once `self.step.future is None` and the primary result has been published, make `_finish` skip the `active()` and pose-invalidation branch and only poll `_publish_papilla`. Alternatively, cancel just the papilla job (not `invalidate()`) when the panel is inactive.

### P2-2 — A cross-quadrant midline pair with a definite spacing violation is reported UNKNOWN, not FAIL
- **Where:** `slicer/ImplantVN/ImplantVNLib/logic/papilla_platform_step.py:2236-2357`.
- **What happens:** the per-quadrant split removes the 11↔21 pair from every engine call.
- **Probe:** platforms 6 mm apart with Ø4 mm implants, i.e. a 2.0 mm edge gap against the 3.0 mm limit. Result: `UNKNOWN ('CROSS_QUADRANT_MIDLINE_UNVERIFIED',)`, and `min_inter_implant_crestal_mm=None`.
- **Why this is avoidable:** edge-to-edge crestal spacing does not depend on the buccal vector, so a definite geometric FAIL is downgraded to UNKNOWN without need.
- **Why only P2:**
  - It complies with the letter of `202-2` ("force UNKNOWN unless any quadrant is FAIL").
  - It is never PASS, and the Vietnamese disclosure is present.
  - The clinician loses a hard spacing FAIL signal.
- **Fix (Wave 26):** run a buccal-independent midline engine call (any placeholder buccal, keep only the `INTER_IMPLANT_CRESTAL_SPACING_VIOLATION` reason) so the FAIL is kept.

### P3-1 — Evaluate and Preview buttons stay disabled until the optional papilla job finishes
- **Where:** `multi_implant_panel.py:256-261`.
- `idle` now requires `_papilla_future is None`. After the primary result is shown, `Đánh giá` and `Xem trước cầu phục hình` stay greyed out for about 9-14 s on real arches (about 2× that with a queued stale job).
- The cancel button is available, but it clears everything.
- Suggestion: gate only on `self.step.future`, and cancel any in-flight papilla job at `_run` (this already happens in `_reset_result`).

### P3-2 — With anisotropic voxels, the grid step is much coarser than needed
- **Where:** `papilla_platform_step.py:1719-1720`.
- `stride = floor(target / min_sp)` is applied to all axes, and `effective_step = max_sp * stride`.
- **Probe:** 0.2×0.2×0.8 mm voxels give a step of `1.6 mm`. The 0.8 mm axis is subsampled ×2 for no reason. Any sink inside [-0.5, 2.5] then has a margin < 1.6, so the result is always `BONE_GRID_PRECISION_BAND`.
- Conservative and honest, but loses information. Suggestion: per-axis stride.

### P3-3 — The `binary_fill_holes` limits are not disclosed
- **Where:** `papilla_platform_step.py:1820-1822`.
- Verified correct: it fills only background components that are 6-connected and enclosed. Open dehiscences, fenestration channels and crestal notches stay byte-identical, and the outer crest is untouched (see the probes in §2).
- **Residual 1:** a void that reaches the outside only through a 26-diagonal (edge or corner) voxel staircase is filled. This is sub-voxel.
- **Residual 2:** an enclosed radiolucent lesion inside the ROI is treated as solid bone, which can make a buccal wall measured through it look thicker.
- Line 3 discloses "AI mask not clinician-confirmed" but not "enclosed voids filled". Suggestion: add that clause.

### P3-4 — Buccal markup wording for multi-quadrant plans
- **Where:** `multi_implant_panel.py:430-436` and `papilla_platform_step.py:2552-2559`.
- The UI has one 2-point `buccal` node. On a multi-quadrant plan, the adapter correctly ignores it (it is never applied across quadrants). Line 3 still says "chưa có 2 mốc hướng má ngoài", even though the user did place them.
- Suggestion: a separate wording such as "mốc hướng má không áp dụng cho nhiều cung hàm".
- Also, inside one quadrant a single vector spans canine curvature (e.g. 11 + 16). This is within the `202-2` directive and the engine projects it orthogonally per fixture; noted for Wave 26 per-site markups.

### P3-5 — The real-arch smoke only exercises the fail-closed path
- Both Lead smokes return `UNKNOWN · NO_CRESTAL_BONE_OVERLAP, BUCCAL_DIRECTION_UNVERIFIED`. This means the engine's 360° rim envelope found incomplete bone coverage at the rim on both arches. No sink, wall or spacing value was actually measured on real data.
- This is consistent with an AI mask or narrow ridge at the demo poses, and the analytic phantoms prove the `[k,j,i]` and sign path (`test_oblique_anisotropic_labelmap_kji_crest_accuracy`, stride 1 and 2). Even so, real-case evidence today is limited to "runs, closed topology, ROI ≈ 0.18 s, honest UNKNOWN".
- Recommendation: the Lead re-smokes with one site placed mid-ridge on each arch, plus a per-fixture coverage readout.

### P3-6 — A papilla publish exception would invalidate the primary result
- **Where:** `multi_implant_panel.py:528`.
- `_publish_papilla` runs through `_guard`, whose `except` calls `self.invalidate()`. The core of `_publish_papilla` has its own `try/except`, but `_apply_papilla_to_report_and_preview()` and `_sync()` run outside it.
- Low probability: the formatter is total and fail-closed, and `SetAttribute` is wrapped. Suggestion: a dedicated `try/except` that sets `QC_UNAVAILABLE` instead of `_guard`.

---

## 2. Adversarial Verification Log

### 2.1 SHA and diff hygiene — PASS
| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `db6142a0` ✔ |
| `git diff --stat 90d4245e..HEAD` | exactly 4 files: preset json (+28), `papilla_platform_step.py` (+1504), `multi_implant_panel.py` (+194 −3), `tests/test_v2_202_...py` (+1034) ✔ |
| `papilla_platform_step.py` removed lines | **0**; the only hunk is `@@ -1094,3 +1094,1507` (append after line 1096) ✔ |
| `_RG_NAMESPACES` (`:83`, used at `:290`) | untouched ✔ |
| `tests/contracts/`, `ivn/` (incl. `ivn/papilla_platform_qc.py`) | 0 changes ✔ |
| `import re` / `re.compile` (AST walk) | 0 in step and panel; the only occurrences are the test's negative assertions ✔ |
| `ast.parse(feature_version=(3,9))` on all 3 `.py` files | clean ✔ |

### 2.2 Clinical and geometric overrides
| ID | Verdict | Evidence |
|---|---|---|
| **202-1** No `frame[:3,1]` | ✔ | String absent from step and panel. With no markup, the engine is fed `_pick_non_collinear_placeholder_buccal` (`:1867-1898`). Buccal-only reasons are stripped (`:2318-2319`), the wall metric is hidden (`:2371-2375`), and the formatter rejects PASS when buccal is unverified (`:2486`, `:2516`). Probes: comfortable geometry without markup → `UNKNOWN (BUCCAL_DIRECTION_UNVERIFIED)`; same geometry with markup → `PASS` (control); thin wall without markup → wall hidden; platform 1.5 mm supracrestal without markup → `FAIL (PLATFORM_SINK_TOO_SHALLOW, BUCCAL_DIRECTION_UNVERIFIED)`, so the geometric FAIL is kept. No "insertion-frame" or "khung hướng lắp" wording (Trim 2). The engine uses `buccal_dir` only for the wall (`papilla_platform_qc.py:2322-2389`); the crest is a 360° envelope, so the placeholder cannot bias sink or spacing. |
| **202-2** Per-quadrant scope | ✔ (see P2-2) | Grouping is at `:2157-2168`. A single `buccal_dir_lps` is used only when `not cross_quadrant` (`:2247-2254`). Multi-site plans require permanent FDI (`:2154`). Probes: 11+21 with per-quadrant buccals → `UNKNOWN (CROSS_QUADRANT_MIDLINE_UNVERIFIED)`; 11+21 with a single global buccal → also `BUCCAL_DIRECTION_UNVERIFIED`; the line-3 disclosure "không chứng nhận cặp qua đường giữa" is present. |
| **202-3** Decoupled UI | ✔ (see P2-1, P3-1) | `_finish` runs `_publish` and then `_publish_papilla` independently (`:527-528`). The timer stops only when both futures are `None` (`:464-469`). Each submission gets its own `threading.Event` (`:442`), checked before ROI, after ROI, after the engine and before diagnostics (`:2214`, `:2237`, `:2277`, `:2312`, `:2410`). `_reset_result` and `dispose` call `_cancel_papilla` (`:629`, `:650`). Class defaults are at `:63-67`. `_sync` uses `getattr(...)`. `test_v2_191`, `test_v2_60`, `test_v2_45` and `test_v2_68` are green. |
| **202-4** `_run` resilience | ✔ | `_start_papilla_qc(ctx)` is called after `self.timer.start()` (`:420-421`). All preparation (`_points("buccal",2)`, `multi.anatomy(...).bone`, submit) sits in `try/except Exception` → `QC_UNAVAILABLE` (`:424-462`). Trim 5 holds: there is no `bone` Model selector, only the LabelMap ROI. |
| **202-5** ReviewGraph on the UI thread only | ✔ | The worker uses `review_graph=None, include_diagnostics=False` (`:38-39`). The adapter raises `MUST_BE_NONE_WITHOUT_DIAGNOSTICS` if a graph is passed in worker mode (probe ✔). The UI uses `rg if type(rg) is ReviewGraph else None` (`:548`). Probe: a spoofed `ReviewGraph` **subclass** on `session.gate.graph` reaches attach as `None`. The test's submit-spy is green. |
| **202-6** Precision band, no max-pool | ✔ | `_within_precision_band` (`:1901-1968`) covers min and max sink, TL collar, verified buccal wall, inter-implant spacing, implant-to-tooth spacing and contact-to-crest. It uses plain stride slicing (`:1784`), never max-pooling. Line 3 shows `±{step:.2f} mm`. Probes (0.4 mm step): sink 2.35 against max 2.5 → `UNKNOWN (BONE_GRID_PRECISION_BAND)`; buccal wall 1.9 against 1.5 → `BONE_GRID_PRECISION_BAND`. `binary_fill_holes` probes (default 6-connected structure): enclosed void filled ✔; fenestration channel open to a face **not** filled (mask identical) ✔; open crestal notch **not** filled (crest unchanged) ✔; a 26-diagonal pin-hole *is* filled (P3-3). |
| **202-7** ROI sphere cap | ✔ | Preset floor is `6.0` (`:1191`, `:1564`). Runtime radius is `max(preset, max_r + min_wall + 2·step + 1.0)` (`:2202-2209`). Probe at stride 1: crest recovered at 15.80 against analytic 15.80, with no cap crest. The test's dehiscence phantoms give `NO_CRESTAL_BONE_OVERLAP` (UNKNOWN, matching the engine's own verdict for that reason, `papilla_platform_qc.py:1270`) or a `FAIL`. |
| **202-8** `[k,j,i]` order | ✔ | Slicing is `data[k,j,i]` followed by transpose `(2,1,0)` (`:1784-1785`). Vertices are mapped with `base_ijk + v·stride` and then `a3`, `t3` (`:1831-1840`). The oblique anisotropic phantom passes within `step/2` for stride 1 and stride 2 (test green). `EditPose.axis_lps` is platform→apex (`logic/implant_edit.py:178`), and the adapter negates it to apical→coronal correctly (`:2089-2094`). |
| **202-9** Disclosures and pins | ✔ | Line 3 always states "bone_level … độ lùi chuyển bệ 0.0 mm" (also for `n==1`) and, for LabelMap input, "mặt nạ xương phân đoạn AI chưa được bác sĩ duyệt". The loader pins ratio `== 1.0` (`:1546`), `min_platform_switch_offset_mm == 0.0` (`:1595`) and collar `0.0`. Probes: 0.9 → `FLUSH_ABUTMENT_RATIO_PINNED`; 0.1 → `PLATFORM_SWITCH_OFFSET_PINNED_ZERO`; roi 5.9 → `ROI_RADIUS_OUT_OF_RANGE`. |
| **202-10** | ✔ | `_RG_NAMESPACES` unchanged; zero `re`. |

### 2.3 Preset loader and PHI/F06 guard (X-1, X-2) — PASS
- Loader features, with locations:
  - `parents[4]` (`:1134`)
  - lexical symlink and junction chain walk, with darwin `/var`, `/tmp`, `/etc` exempt (`:1344-1390`)
  - `O_NOFOLLOW` (`:1424`)
  - bounded read of at most 65536 bytes (`:1439-1448`)
  - `(st_dev, st_ino)` triple check (lstat, resolved, fstat) (`:1432-1438`)
  - str-only `fspath` (`:1476-1485`)
  - `_JSON_LOADS` bound at module load, with `parse_constant` and a duplicate-key hook (`:1125`, `:1491-1495`)
- Probes, all with the expected static zero-echo code:
  - real file under `/var/folders` → OK
  - symlinked parent directory → `SYMLINK_PATH_REJECTED`
  - symlinked leaf → `SYMLINK_PATH_REJECTED`
  - bytes `PathLike` → `INVALID_PRESET_PATH`
  - raw `bytes` → `INVALID_PRESET_PATH`
  - `NaN` → `NON_FINITE_JSON_CONSTANT`
  - duplicate key → `DUPLICATE_JSON_KEY`
  - 70 KB file → `PRESET_FILE_TOO_LARGE`
  - "mật độ" in the disclaimer → `DISCLAIMER_POLICY_REJECTED`
- **F06 and slash sweep:** checked the disclaimer plus 11 formatted status texts (PASS, FAIL, UNKNOWN, band, cross-quadrant and error paths) for case-insensitive `cort`, `density`, `mineral`, `bmd`, `calibrated`, `mật độ`, `hounsfield`, `misch`, `lekholm`, `zarb`, word tokens `HU`, `GV`, `D1`–`D5`, and `/` or `\`. Result: **0 hits**. Every line also passes through `validate_clean_identifier` and `_HAS_LOCAL_ID_MARKER` inside the formatter (`:2569-2584`).
- **Formatter fail-closed:** a worker-mode bundle without diagnostics renders the static `UNKNOWN (QC_UNAVAILABLE)` line. A tampered `PASS` with unverified buccal also renders `QC_UNAVAILABLE`.

### 2.4 Runtime
```
.venv (ivn → AUDIT-WAVE25-202/ivn/__init__.py, Python 3.14.6)
pytest -q tests/test_v2_202_wire_papilla_platform_qc.py tests/test_v2_191_wire_bridge_qc.py \
          tests/test_v2_60_clinical_gates_and_multi_canal.py      → 212 passed in 128.66s
pytest -q tests/test_v2_45_cache_and_panel_guards.py tests/test_v2_68_slicer_panel_p2_cleanup.py
                                                                    → 79 passed in 2.07s   (_sync touched)
Independent adversarial probe script (42 probes)                    → 41 ✔, 1 probe-authoring error
  (I fed an already-diagnosed bundle; re-run with a true worker bundle → fail-closed UNKNOWN ✔)
```
- The probe script is kept outside the repo, in the auditor scratch directory `brain/cba2de0d-.../scratch/probe_202.py`. Nothing was written to the repo except this report, and nothing was committed.
- **Real-arch evidence (Lead, PythonSlicer 3.9.10, on top of `#205`; cited, not reproduced):**

| Arch | ROI faces | Step | ROI time | Full time | Topology | Status |
|---|---|---|---|---|---|---|
| `real_lower` | 43,984 | 0.40 mm | 0.18 s | 9.39 s | ok | UNKNOWN |
| `real_upper` | 57,152 | 0.35 mm | 0.17 s | 14.35 s | ok | UNKNOWN |

  The ROI is well under the about 22k-face / 1.5 s concern from Step 2, as far as ROI extraction is concerned; see P3-5 for what the smoke does and does not prove.

## 3. Pass / Fail Reasoning
- **No false PASS found.** Missing buccal markup, a multi-quadrant midline, a margin smaller than the grid step, an unmeasured contact (`PAPILLA_EVIDENCE_UNAVAILABLE` on the 2-site UI path), a tampered bundle, or missing diagnostics all yield UNKNOWN or FAIL. Geometric FAILs survive the buccal-unverified path.
- **ReviewGraph is never touched off the UI thread**, and spoofed subclasses are rejected.
- **The preset loader is hardened to the X-1 spec**, and every emitted line is F06-clean.
- **Diff scope is exact:** 4 files, append-only in the step module, contracts and engine untouched.
- **The two P2s:** the drawer-collapse window wipes the primary result, and a cross-quadrant spacing FAIL is shown as UNKNOWN. Both fail in the safe direction and fall within or near the letter of the Step-2 directives. They should be tracked for a Wave 26 follow-up, together with the 4-loader consolidation (Trim 4) and the deferred `bone` Model selector (Trim 5).
