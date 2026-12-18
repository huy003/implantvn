# AUDIT — Wave 25 Slice 3 · #200 WIRE-LATERAL-SINUS-WINDOW-QC (V2-162 → Step 3 `SinusPanel`)

- **Audited SHA:** `fb5fef9a` (branch `team/WAVE25-WIRE-LATERAL-SINUS`, worktree `AUDIT-WAVE25-200`)
- **Base `main` SHA:** `ff86e5dd`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent, cross-vendor, Step 5)
- **Date:** 2026-12-19
- **Reference:** Opus Step 2 review `wave25_c1_opus_review.md` (X-1..X-4, 200-1..200-5, Trim 4)

## VERDICT: PASS

**Severity tally: P0: 0 | P1: 0 | P2: 2 | P3: 3**

No blocking defect. All Step 2 overrides X-1, X-2, X-3, X-4 and 200-1..200-5 are implemented and were verified by reading the code, by the shipped tests, and by an independent adversarial probe. The two P2 items do not block the merge. Fix them in a follow-up WP.

Verification level: the code ran under `.venv` pytest with fake Qt/Slicer, and the adapter ran on the `real_upper`/`real_lower` bundle geometry (via `IMPLANTVN_DEMO_BUNDLE_DIR`). This is **not** a `PythonSlicer` GUI run, **not** a Windows run, and **not** a clinical sign-off.

---

## Findings

### P2-1 — The certified *lower-bound* floor point is used as the floor plane, so the inferior-border height is overestimated (min-ledge check is anti-conservative), and the screen does not say so
- **Where:** `slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py:595-614` (`_certified_lateral_floor_point`) → `:692` → `slicer/ImplantVN/ImplantVNLib/logic/lateral_sinus_window_step.py:1467` (`sinus_floor_plane_point_lps=floor_pt`).
- **What:** `ivn/sinus.py:147-149` defines `sinus_floor_lower_bound_point_lps` as the point that true bone reaches *at least* along the measurement ray. In the maxilla, the true floor is therefore at or **above** this point. The code computes `inferior_border_height_above_floor_mm = border − floor_lb`, so the result is **≥** the true height (by up to about one voxel step).
  - For `min_inferior_border_above_floor_mm` (2.0 mm bony ledge), this is anti-conservative: a true 1.6 mm can be reported as about 2.0 mm.
  - For `max_inferior_border_above_floor_mm` it is conservative.
  - The same docstring also warns *"Do NOT project it onto another axis / offset platform (sloping floor)"*. The window sits buccal to the axis, about 8 mm off it, and V2-162 models the floor as a plane perpendicular to the superior direction.
- **Why not P1:**
  - 200-2 explicitly chose this point, and the code follows the override exactly.
  - The panel always passes `psaa_vessels=()` and `obstacles=()`, so the panel verdict is structurally **never PASS**. It is `UNKNOWN` (PSAA_UNASSESSED / OBSTACLES_UNASSESSED) or `FAIL`.
  - The risk is limited to the per-row number shown to the clinician.
- **Follow-up:** Add a Vietnamese disclosure: *"sàn xoang lấy theo cận dưới đã chứng nhận trên trục implant, xem như mặt phẳng vuông góc trục; sàn dốc tại vị trí cửa sổ chưa đánh giá; chiều cao bờ dưới có thể lớn hơn thực tế khoảng 1 voxel"*. Alternatively, subtract `discretization_mm` (or use an upper-bound floor) for the min-ledge comparison. This needs an Owner or Lead decision.

### P2-2 — The preset loader has no explicit inode or device TOCTOU binding
- **Where:** `lateral_sinus_window_step.py:1094-1159` (`_read_regular_preset_text`).
- **What:** `lstat(path)` / `lstat(resolve(path))` (`:1098`, `:1113`) are never compared to `fstat(fd)` (`:1132`) on `st_dev`/`st_ino`. A directory in the parent chain could be swapped between `_assert_no_symlink_chain` and `os.open`. `O_NOFOLLOW` only protects the leaf.
- **Mitigation already present:**
  - Leaf `O_NOFOLLOW`.
  - `fstat` `S_ISREG` and the 65536 B cap.
  - Strict exact-key and exact-type schema validation.
  - Only one allowed `preset_source`.
  - The F06-validated disclaimer.

  The worst case is that a well-formed alternative threshold file gets loaded by an attacker who already has write access to the config's parent directories.
- **Why not P1:** the Step 2 review named `crown_implant_ratio_step.py:610-1020` as the reference template, and that template has no `st_ino` check either (`grep st_ino slicer/` returns no hits). This is parity with the accepted template. The orchestrator checklist asks for an "inode TOCTOU check", and it is **not present**.
- **Follow-up:** Add `(st_dev, st_ino)` equality between the pre-open `lstat` and the post-open `fstat`, across all `*_step.py` loaders as one cross-cutting hardening WP.

### P3-1 — `run_lateral_window_qc` catches broad `Exception` and maps it by error-message substring
- **Where:** `sinus_panel.py:704-710`.
- **What:** It fails closed, and only static text is ever shown, so it is zero-echo. But a programming error (for example an `AttributeError` on a malformed implant) is shown as `QC_UNAVAILABLE` and is indistinguishable from a domain rejection. `"QC_UNAVAILABLE"` is not a key in `_STATIC_ERROR_STATUS_MAP`; the formatter's fallback produces the identical text, so this is cosmetic.

### P3-2 — The real-bundle test skips silently when bundles are absent
- **Where:** `tests/test_v2_200_wire_lateral_sinus_window_qc.py:1136-1140`.
- **What:** `except Exception: pytest.skip(...)` hides a missing `IMPLANTVN_DEMO_BUNDLE_DIR`. In this worktree, without the env var, the test **skipped**, while `test_v2_162::test_real_anonymized_cbct_smoke` hard-**failed**. Prefer the `test_v2_162` pattern: assert that `manifest.json` exists.
- **Also:** the real-bundle test uses `real_upper` bone-centroid geometry with a synthetic implant and floor point. It does not run `sinus_step` (certified lateral lift) on the real CBCT, so it does not exercise the panel end to end. The UI is covered only by fake Qt. Record this as the verification level.

### P3-3 — Process: no WP gate DONE file for this slice ID
- **What:** `scripts/check_wp_gate.py --wp WIRE-LATERAL-SINUS-WINDOW-QC` (and `--wp 200`) report `Missing DONE file outputs/agent_mailbox/to_claude/<ID>_DONE.md`. `--wp V2-162 --base ff86e5dd` reports **OK**. The Lead must create or point to the DONE file at merge time.

---

## Checklist verification

### 1. Exact SHA and diff hygiene — PASS
- `git rev-parse --short HEAD` = `fb5fef9a`.
- `git diff --stat ff86e5dd..HEAD` touches exactly 4 files:
  - `config/presets/lateral_sinus_window_qc_ivn.json` (+29)
  - `logic/lateral_sinus_window_step.py` (+750)
  - `ui/sinus_panel.py` (+271/−17)
  - `tests/test_v2_200_wire_lateral_sinus_window_qc.py` (+1195)
- The step file has a single hunk, `@@ -835,0 +836,750 @@`. It is append-only, and lines 1–835 are untouched (X-3).
- `tests/contracts/` has zero diff lines.
- No `import re` or `re.compile` in the step file (X-4).
  - The new imports are `_Mapping`, `_dataclass`, `_os`, `_Path`, `_stat`, `_sys`, and `ivn.lateral_sinus_window_qc`. None starts with `re`.
  - `sinus_panel.py` matches `"import re"` only through the pre-existing `from dataclasses import replace`, which is also present at base.
- `ast.parse(..., feature_version=(3, 9))` is clean for all 3 Python files.

### 2. Preset loader and PHI/F06 (X-1, X-2) — PASS (see P2-2)

**Path and file handling:**
- `parents[4]` → `config/presets/...` (`:860-862`).
- Lexical and absolute parent-chain symlink and junction rejection, with the darwin `/var`, `/tmp`, `/etc` exemption (`:1046-1091`).
- `O_NOFOLLOW` (`:1125`).
- `fstat` `S_ISREG` and ≤ 65536 B, plus a bounded read loop (`:1132-1144`).

**JSON parsing:**
- `_JSON_LOADS = json.loads` is bound at module level (`:855`) and called with `parse_constant` and `object_pairs_hook` (`:1185-1189`).

**Schema:**
- Exactly 11 top-level keys (`:866-880`, `:1197`).
- Exactly 3 `assumptions` keys (`:881-887`, `:1227`).
- `parameters` must equal `_THRESHOLDS_FIELDS`, which is derived from `dc_fields(LateralSinusWindowThresholds)` = 11 keys (`:100`, `:1240`).

**Paths and errors:**
- A `bytes` path is rejected as `INVALID_PRESET_PATH`. A `PathLike` that returns bytes is rejected as `EMPTY_PRESET_PATH`, with zero echo (probe verified).
- Every `except` branch re-raises a static code with `from None`.

**F06 and forward slash:**
- No `/` and no F06 tokens in `disclaimer_vi`.
- The loader itself re-validates the disclaimer with `validate_clean_identifier(ascii_only=False, max_len=1024)` (`:1028-1043`).
- Probe-verified clean (with `/` absent):
  - the QGroupBox title, the QLabel note, 4 form labels, 2 button labels, and the node name
  - all 5 static error lines and the UNKNOWN fallback
  - formatter output for every psaa/obstacle-assessed combination
  - formatter output with **all** `LATERAL_SINUS_WINDOW_FAILURE_REASON_SET` codes injected

**Vectors (X-2):**
- `center_lps`, `buccal_normal_lps`, `superior_dir_lps`, and `sinus_floor_plane_point_lps` are each passed as `tuple(float(x) for x in v)` (`:1460-1467`).
- numpy `float32` floor and `ndarray` window-center inputs were accepted by the probe.

### 3. Clinical safety and UI lifecycle (200-1..200-5) — PASS

**200-1 (`window_center` point)**
- `names` contains `"window_center"` (`sinus_panel.py:476-481`).
- `_place_point` calls `_clear_lateral_window_qc()` instead of `_invalidate()` for `window_center` (`:485-488`).
- `_point_handler` and `_watch_point(node, handler=...)` are kind-aware (`:328-335`), and `refresh()` re-watches through `_point_handler(kind)` (`:437`).
- `_toggle_draft` hides and shows `window_center` together with `direction` and keeps `if not active: return` (`:238-255`).
- `clinician_sinus_mask` and `CLINICIAN_SINUS_INPUT` are untouched.
- Probe: all 4 point events (Added, Modified, Removed, TransformModified) plus re-placing the point leave `panel.result` (including `.lift`) as the identical object.

**200-2 (certified floor gate)**
- All 5 conditions are present (`:595-614`), plus rejection of bool elements.
- Probe, 9 parametrized cases, all → `MISSING_CERTIFIED_FLOOR` with `last_lateral_window_qc is None`:
  - `rbh_status` UNKNOWN
  - no lift
  - crestal approach
  - lift UNKNOWN
  - floor `None`
  - floor contains NaN
  - floor of shape (2,)
  - floor of bools
  - floor of shape (3,1)

**200-3 (window inputs)**
- Empty or whitespace input → `MISSING_INPUT` ("chưa nhập đủ…"). There are no defaults.
- Comma decimals work: probe `"10,5"` gives `width_mm == 10.5`.
- These inputs → static `INPUT_INVALID` with no echo: `inf`, `nan`, `1e400`, `0` width, `0` wall, `-1` wall, `-0.1` radius, and `"10;rm"` (the probe confirmed `rm` is absent from the status).
- A radius of `0` is accepted.

**200-4 (implant axis)**
- `superior_dir_lps` is the normalized `implant.axis_lps` (`step:1407-1426`).
- These fail closed:
  - `implant is None` or non-maxilla → `NON_MAXILLA_OR_AXIS`
  - `axis z ≤ 0`, including the horizontal `(1, 0, 0)` → `NON_MAXILLA_OR_AXIS`
  - collinear window center → `QC_UNAVAILABLE`
  - mandible panel → `NON_MAXILLA_OR_AXIS`
- The tilt disclosure appears in the QLabel note, the formatter's line 3, and the preset disclaimer.
- Analytic oracle (independent probe):
  - axis +S, floor z=0, center z=10, h=8 → inferior border = 6.000 mm exactly.
  - Implant tilted 30° about L → border = (c·s) − h/2 = 4.660 mm, and `implant_axis_tilt_from_superior_deg` = 30.0. Matches to 1e-9.

**200-5 (field and review-graph lifecycle)**
- The window `QLineEdit`s are not in `_case_fields`. They live in their own `_window_fields`, wired to `_clear_lateral_window_qc` (`:224-231`), and are cleared in `_reset_fields` (`:341-344`).
- `_clear_lateral_window_qc` is called from `_invalidate` (`:290`), `_on_scene_close` (`:387`), and `dispose` (`:464`).
- The `attach_sinus_panel` signature is unchanged. `_get_review_graph` and `_get_pathway` are set inside `if isinstance(panel, SinusPanel):` in `register_sinus_step` (`:787-798`).
- `type(rg) is _REVIEW_GRAPH_CLS` (`:686`). Probe: a spoofed `ReviewGraph` subclass is passed as `None` (`review_graph_attached is False`), and `(rg.a, rg.log)` are unchanged.
- Class-level bare-instance defaults are present (`:29-43`).

---

## Adversarial verification log

Environment: macOS, `../../implantvn/.venv/bin/python`, `LANG=LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=~/Desktop/implant/implantvn/outputs/demo_bundles`.

| Run | Result |
|---|---|
| `pytest tests/test_v2_200_* tests/test_v2_162* tests/test_v2_166*` (no bundle env) | 99 passed, 1 skipped (`test_v2_200` real-bundle), 2 failed (`test_v2_162` real smoke, missing `outputs/demo_bundles` in worktree; environment, not code) |
| Same, with `IMPLANTVN_DEMO_BUNDLE_DIR` set | **102 passed** (100 s) |
| `pytest test_audit_a1135 test_v2_45 test_v2_68 test_wave20_clinical_p1_abutment_stackable_sinus_gate` (other `SinusPanel` consumers) | **198 passed** |
| Independent probe `/tmp/ivn_probe_200/test_probe_200.py` (30 cases, outside repo) | **30 passed**: F06 and `/` over all reasons, statics, formatter combos, and UI literals; symlinked parent dir (absolute, str, relative cwd) rejected with zero echo; FIFO; oversize; bytes; bytes-PathLike; NaN; duplicate key; bool param; PSAA flag; F06 disclaimer injection; spoofed `ReviewGraph` subclass; `window_center` events preserve `result.lift`; 9 uncertified-floor cases; 10 bad-input cases; comma decimal plus zero radius; 3 axis and collinear cases; mandible panel; analytic 0° and 30° inferior-border oracle |
| AST `feature_version=(3,9)` on the 3 Python files | clean |
| `check_wp_gate.py --wp V2-162 --base ff86e5dd` | OK |
| `check_wp_gate.py --wp WIRE-LATERAL-SINUS-WINDOW-QC` | FAIL: missing DONE file only (P3-3) |

## Pass/fail reasoning

There are 0 P0 and 0 P1 findings. Every mandated override is present and verified both behaviorally and by reading the code. Several properties hold by construction:
- Moving the window center can never wipe `self.result` or the certified lift.
- An uncertified, absent, or non-finite floor fails closed.
- Empty fields never take defaults.
- A non-maxilla case or an inferior-pointing axis fails closed.
- `ReviewGraph` is checked by exact type and never mutated.
- Every emitted string is clean under F06 and contains no `/`.
- The panel can never show PASS while PSAA and obstacles are unassessed.

P2-1 is a clinical-disclosure gap that comes from the 200-2 design choice, not from an implementation bug. P2-2 matches the accepted reference template. Both should be tracked as follow-up WPs. **VERDICT: PASS**, merge-eligible once the Lead resolves the P3-3 gate DONE file.
