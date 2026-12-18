# AUDIT — Wave 22 Slice B `#193 WIRE-DRILL-SEQ-QC`

- **Audited SHA:** `0dfbc563` (`team/WAVE22-WIRE-DRILL-QC`), **base** `4b9836ff`
- **Author:** Google Gemini 4 Neon High
- **Auditor:** Anthropic Claude Opus 5.5 High (max5x), Step 5 independent cross-ecosystem audit
- **Date:** 2026-12-18
- **Verification level:** synthetic fixture (`simulated_drill_inputs` Ø4×10) + `.venv` pytest + `PythonSlicer 3.9.10` pytest. The real `real_lower`/`real_upper` catalog kit was **not** exercised: only `config/catalogs/SYNTHETIC.json` exists, and the simulated kit rejects any plan other than Ø4×10. No clinical acceptance.

**VERDICT: PASS (P0 0 / P1 0 / P2 1 / P3 2)**

## Evidence

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Scope: only the 4 Slice B files changed | PASS | `git diff --stat 4b9836ff..0dfbc563`: exactly `config/presets/drill_sequence_qc_ivn.json`, `logic/drill_sequence_qc_step.py`, `ui/drill_protocol_panel.py`, `tests/test_v2_193_wire_drill_sequence_qc.py`. 0 files under `tests/contracts/` or `ivn/`. |
| 2a | Preset loader fails closed with zero echo (34 adversarial cases + 5 bad path types) | PASS | Probe `/tmp/aw22probe/probe.py` (outside the repo). It planted a secret token in file names and values. Every case was rejected with a message that contains neither the secret, the temp path, nor `\n`. Cases: missing file, `NaN`, `Infinity`, `1e999`, a 400-digit int, duplicate key, missing key, unknown top-level key, unknown parameter key, trailing `\n` on `preset_id` and `preset_source`, token containing a space, `true` and str as numeric, `requires_doctor_confirmation` = `false` and `1`, wrong tier/mode/label, blank disclaimer, negative values, `-0.0`, magnitude above 1e6, `nominal_rpm` = 0, min clearance > max play, `require_irrigation` = `1`, `parameters` as a list, top level as a list, truncated JSON, invalid UTF-8, nesting 100k deep. Path types `123`, `b"x"`, `""`, `"  "`, `["a"]` were all rejected. All wraps raised by the loader use `from None`. |
| 2b | int → float coercion; token check equivalent to `\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z` | PASS | Default preset gives `nominal_rpm=800.0`, type `float`; every threshold is a `float`. `_is_valid_preset_token` uses exact `type(...) is str` + frozenset membership, with no `re`, which rejects trailing `\n`. |
| 2c | V2-112 invariants (anti-regex / AST / monkeypatch-proof) still hold | PASS | `tests/test_v2_112_guided_osteotomy_sequence_qc.py` passes in the 254-test `.venv` run. The module has no `import re`. Callables are bound to module aliases (`_JSON_LOADS`, `_EVAL_SEQ_QC`). |
| 3a | Exact rational depth frame | PASS | `drill_sequence_qc_step.py:1246` gives `target_f = _dec_frac(plan.length_mm) + _dec_frac(kit.drill_tip_length_mm)`. `:1258` raises a frame mismatch unless `_dec_frac(tip_depth_mm) - stack_f == target_f`. Independent property probe: 200,000 random 1–3-decimal inputs reproducing `build_drilling_sequence`'s `float(exact_total)` gave **0** spurious mismatches. |
| 3b | `is_countersink=False`, no `min_target_depth_mm`, no `review_graph` | PASS | `:1279` `is_countersink=False`. The adapter body contains neither `min_target_depth` nor `review_graph`. |
| 3c | Disclosure appears on both PASS and FAIL lines; `None` metrics shown as `—` | PASS | `:1324` builds the disclosure once and appends it to both the PASS and FAIL returns. PASS line on the synthetic case: `…ΔØ_max 0.50 mm · Ø_cuối 3.00 mm · Giả định: RPM 800 & tưới nguội (không đo) · khe ống–mũi chỉ kiểm va chạm, CHƯA kiểm dẫn hướng (thiếu Ø thân/khoá mũi)`. Non-float or `None` metrics render as `"—"`. |
| 4a | Python 3.9 AST | PASS | `ast.parse(..., feature_version=(3, 9))` succeeds on all 3 `.py` files. |
| 4b | Panel lifecycle | PASS | `drill_protocol_panel.py:37` stores `_qc_preset_path` before `clear()` at `:38`. In `refresh`, `self.sequence = sequence` is at `:85`, after the table fill. QC runs at `:88`, before `setCurrentCell(0, 0)` at `:100`. On an exception, `:89–92` sets `UNKNOWN` + `sequence_qc_error="QC_UNAVAILABLE"` without `str(exc)` and without calling `clear()`. |
| 5a | `.venv` pytest (5 files) | PASS | **254 passed** in 12.33 s |
| 5b | `PythonSlicer 3.9.10` pytest (2 files, UTF-8 env) | PASS | **51 passed** in 4.92 s |

## Findings

### P2-1 — Collision clearance ignores the drill-stop bore
`slicer/ImplantVN/ImplantVNLib/logic/drill_sequence_qc_step.py:1250` (also `:1262-1265`)

The adapter derives `sleeve_inner_diameter_mm` and the radial clearance from `sequence.sleeve.inner_diameter_mm` only. However, `build_drilling_sequence` (`ivn/drill_protocol.py`) routes the drill through **both** the sleeve and the drill-stop bore: it rejects `diameter >= min(sleeve.inner_diameter_mm, kit.drill_stop.inner_diameter_mm)`. Meanwhile `_check_stop` only requires `bore < contact`, so the stop bore is allowed to be narrower than the sleeve.

- **Failure scenario:** sleeve inner Ø5.0, stop bore Ø4.21, final drill Ø4.2.
  - QC reports a radial clearance of 0.40 mm and passes `min_sleeve_radial_clearance_mm=0.02`.
  - The real narrowest clearance is 0.005 mm.
  - The status line still says "khe ống–mũi chỉ kiểm va chạm", which implies the collision was checked.
- **Why not visible today:** the synthetic kit uses bore == sleeve inner, so no current test shows the gap.
- **Fix:** use `min(_dec_frac(sleeve.inner_diameter_mm), _dec_frac(kit.drill_stop.inner_diameter_mm))` as the collision bore, or disclose the stop bore explicitly.
- **Not a blocker:** the output is ESTIMATED/draft_ai and needs doctor confirmation, and `build_drilling_sequence` still guarantees clearance > 0.

### P3-1 — Unexpected exceptions leave a stale panel status
`slicer/ImplantVN/ImplantVNLib/ui/drill_protocol_panel.py:89`

The except tuple is narrow. An exception outside it, such as `AttributeError`, `KeyError` or `OverflowError` from an unforeseen path, propagates out of `refresh()` after `self.sequence` and the table are already populated. The status then still reads `BLOCKED · Chưa có trình tự khoan` from `clear()` at `:70`, which contradicts the filled table. Raising is fail-safe, but the state is inconsistent. Suggestion: add a final `except Exception` that maps to the same `QC_UNAVAILABLE` / UNKNOWN branch, still with zero echo.

### P3-2 — Formatter duck-types `qc` and does not check `qc` against `diag`
`slicer/ImplantVN/ImplantVNLib/logic/drill_sequence_qc_step.py:1308`

`format_drill_sequence_qc_status` accepts any object that has the two attributes, and does not confirm that `qc` and `diag` come from the same evaluation. The PASS/FAIL verdict comes from `diag`, while the metrics come from `qc`. All current callers pass a matched triple, so this has no impact today. Hardening: require `type(qc) is OsteotomySequenceQC` and cross-check `qc.overall_status == diag["overall_status"]`.

## Notes (no finding)
- `nominal_rpm` > `max_rpm` (e.g. 5000) and `assumed_irrigation=false` are accepted by the loader. These are valid configurations: the QC then reports a visible FAIL, so the check is not tautological.
- `DEFAULT_DRILL_SEQUENCE_QC_PRESET` uses `parents[4]`, which assumes the dev-repo layout, like the sibling step modules.
- No `[CXM]` geometry/tolerance claim was introduced: the preset is labelled `ivn_estimated_no_bsr_formula` / ESTIMATED / RESEARCH ONLY.
