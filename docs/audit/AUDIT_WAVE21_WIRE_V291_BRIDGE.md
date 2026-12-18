# AUDIT — Wave21-B `#191 WIRE-V291-BRIDGE-QC`

- **Audited SHA:** `548995c1` (`team/WAVE21-WIRE-V291-BRIDGE`), base `9be735f3`
- **Author:** Google Gemini 4 Neon High
- **Auditor:** Anthropic Claude Opus 5.5 High (max5x), Step 5 independent cross-ecosystem audit
- **Date:** 2026-12-18

**VERDICT: PASS — (P0 / P1 / P2 / P3) = (0 / 0 / 1 / 2)**

There are no blocking defects. P2-1 is a one-line regex fix (`match` → `fullmatch`). It is strongly recommended as a fix-forward before or right after merge, because it is the one dirty-`preset_source` variant that gets past the loader.

## Evidence

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Scope | PASS | `git diff --stat 9be735f3..548995c1`: 6 files, all inside Slice B (`config/presets/bridge_biomechanics_ivn.json`, `ivn/bridge.py`, `ivn/planner.py`, `multi_implant_step.py`, `multi_implant_panel.py`, `tests/test_v2_191_wire_bridge_qc.py`). 0 files under `tests/contracts/`. No Slice A files (`prosthetic_step.py` / `ProstheticPanel`) touched. |
| 2 | Preset loader fails closed with zero echo | PASS with P2-1 | Independent probe: 31 malformed inputs, with a canary string in both the file name and the values. Rejected: missing file, `NaN`, `Infinity`, `1e999`, 400-digit int, 5001-digit int, `true` as a number, `requires_doctor_confirmation=false` and `=1`, missing/extra top-level key, missing/extra parameter key, duplicate key, wrong `evidence_tier` / `review_mode` (str and list), non-ASCII / path / whitespace `preset_source`, `n_stations` 0 / 1025 / 21.0, negative compression, string area, list `parameters`, array root, BOM, syntax error, 100k-deep nesting. No message echoed a raw value or a path. **One input was accepted:** a `preset_source` with a trailing `\n` (P2-1). |
| 3 | `_v291_select_critical_vertex_planes` (B3/T3) | PASS | `ivn/bridge.py:1552-1720`. `must_crit` keeps all 6 local-minimum arrays (`A/I/Z/h/w/r2`), `{0, m_pts-1}`, threshold violations, the `_bay_has_dip` discontinuities, top-48 (A/Z/h/w) and top-32 (I/r2), and the 64 x-uniform anchors. Tolerances are unchanged. `aux_crit` holds only `abs(sl_r-sl_l) > 0.05*max(...)` kinks, with no sign filter. The budget is 512, and `len(must_crit) > 512` gives a ranked truncation over `must_crit` with `exceeded=True`. Aux planes only fill the remaining headroom, and they never set `exceeded`. Caller `ivn/bridge.py:3086` raises only when `vx_budget_exceeded and connector_status == "PASS"`. |
| 3b | Independent dense-mesh probe | PASS | 799 unique planes with an alternating ±0.03 mm jitter that produces hundreds of real local minima, plus one waist at x=6. **Waist below `req_area`:** budget exceeded (512 kept, `exceeded=True`), result `FAIL`/`FAIL`, `min_area_mm2 = 4.6` exactly (error 0.0 against the analytic 4·1.0·1.15). **Everything passing on the same mesh:** `BridgeError("...cannot certify PASS")`, so no false PASS. **Height-only waist** (A = 14.4 > 6, h = 2.4 < 2.5): `FAIL`, `occluso_gingival_height_below_min`. |
| 4 | Planner (B1/B4/B5) | PASS | `ivn/planner.py:3277-3324`: `BridgeBiomechanicsLimits` rejects bool, complex, non-finite, out-of-range and non-int `n_stations` (1..1024, the same as `_V291_MAX_STATIONS`). `ivn/planner.py:3413`: `bridge_qc_limits=None` defaults to the legacy path, and `test_legacy_planner_call_without_bridge_qc_limits_unaffected` is green. `:3460-3486`: per-link `(u_a.center_lps, u_b.center_lps)`, `occlusal_axis_lps=collision_settings.crown.direction_lps`, `bridge_id=f"R{u_a.site_fdi}_R{u_b.site_fdi}"`. Only `except BridgeError` is caught; it sets `bridge_qc=()` and `bridge_qc_error="bridge_qc_uncertifiable"` (fixed ASCII, no `str(exc)`), and `bridge` is kept. `blocked` (`:3339-3352`) is True on an empty tuple, any non-PASS result, or an error. |
| 5 | Step and Panel (B2/B4/G2) | PASS | Py3.9 AST (`feature_version=(3,9)`) is clean on all 4 touched `.py` files. `describe` (`multi_implant_step.py:642`) and `_publish` (`multi_implant_panel.py:407`) both pass `bridge_qc or None`, never `()`. `evaluate` loads the preset fail-closed before `wax_up.prepare`, then checks `cancel.is_set()` (`:546-548`) and again after evaluation. The panel re-checks the `ESTIMATED` / `draft_ai` / `requires_doctor_confirmation` labels on each item. `UNKNOWN` is shown when there is an error or the summary is UNKNOWN. Preview node: `SaveWithScene(False)`, plus `ImplantVN.BridgeQCStatus` and `ImplantVN.PresetSource`. The diff has no `ReviewGraph` mutation. |
| 6a | `.venv` pytest (the 7 listed files, `-n 4`) | PASS | `368 passed in 179.37s` |
| 6b | `PythonSlicer 3.9.10` (`test_v2_191` + `test_v2_24`) | PASS | `52 passed in 58.01s` (UTF-8 env) |

The verification level is synthetic meshes plus PythonSlicer headless only. This audit did not run anything on `real_lower`/`real_upper` and has no clinical sign-off.

## Findings

### P2-1: the preset token regex accepts a trailing newline, so a dirty `preset_source` / `preset_id` gets through
- **Where:** `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py:53` (`_BRIDGE_PRESET_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")`), used through `.match()` at `:140` and `:144`.
- **Failure:** Python's `$` also matches just before a final `\n`. In the probe, `"preset_source": "ZZCANARY_9f3\n"` was **ACCEPTED**. The newline then goes into `MultiImplantAssessment.bridge_qc_preset_source`, the `describe()` report line, and the MRML attribute `ImplantVN.PresetSource` (`multi_implant_panel.py:422-424`). The same applies to `preset_id` → `source`.
- **Impact:** provenance labels only. Thresholds and the PASS/FAIL gate are not affected. It does break the checklist requirement that a "dirty `preset_source`" fails closed, and it falls short of the Slice A sibling, which uses `re.compile(r"\A[A-Za-z0-9_.-]{1,64}\Z", re.ASCII)` with `.fullmatch` (`prosthetic_step.py:689,725`).
- **Fix:** use `_BRIDGE_PRESET_TOKEN_RE.fullmatch(...)` and/or `\Z` with `re.ASCII`, and add a `"src\n"` case to `test_preset_loader_validation_and_zero_echo`.

### P3-1: the loader does not always raise `ValueError`
- **Where:** `multi_implant_step.py:93` (`float(val)` in `_preset_require_finite_number`) and `:121-129` (`json.loads`).
- **Failure:** a 400-digit integer threshold raises `OverflowError` (`int too large to convert to float`). 100k-deep nesting raises `RecursionError`. A 5001-digit integer raises Python's int-digit-limit `ValueError`, whose message includes the digit count (not the value).
- **Impact:** the loader still fails closed: the panel's `_guard` catches `Exception`, shows `BLOCKED`, and echoes no value or path. Only the error contract is inconsistent. `BridgeBiomechanicsLimits.__post_init__` already catches `OverflowError` (`planner.py:3311`).
- **Fix (optional):** catch `(OverflowError, RecursionError, ValueError)` and re-raise with fixed ASCII messages.

### P3-2: a closing PASS-path comment is misleading (documentation only)
- **Where:** `ivn/bridge.py:1705-1706`, the comment "Prioritize the 512 most threatening mandatory planes ... caller fails closed if PASS!"
- **Note:** the behaviour is correct, and the probe confirmed it raises. When the budget is exceeded, any feature that ranks below the 512 lowest-margin planes is dropped, so a FAIL verdict there is reported on a subset. The reported FAIL is still a real FAIL, because the true minimum ≤ the reported minimum < the requirement. A one-line comment saying "FAIL under truncation is sound because the reported min is an upper bound on the true min" would help future auditors. No code change is required.

## Probe artefacts
The probe script `/tmp/a191probe/probe.py` was not committed. It imports the test helpers `_make_dense_variable_rect_beam` and `_valid_preset_dict` and monkeypatch-spies `_v291_select_critical_vertex_planes` to record the plane count and the `exceeded` flag. No `ivn/`, `slicer/`, `config/` or `tests/` file was modified, and nothing was committed.
