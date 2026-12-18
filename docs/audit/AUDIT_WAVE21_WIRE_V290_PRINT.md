# AUDIT — Wave21-A `#190 WIRE-V290-PRINT-READINESS`

- **Exact Audited SHA:** `d64d6714` (`d64d671473d95d558d67c090cd361c4552909554`), base `f59940e5`
- **Branch:** `team/WAVE21-WIRE-V290-PRINT` (audit worktree `team/AUDIT-WAVE21-WIRE-V290-PRINT`)
- **Author:** Google Gemini 4 Neon High
- **Auditor:** Anthropic Claude Opus 5.5 High (max5x) — independent, cross-ecosystem
- **Date:** 2026-12-18

## VERDICT: PASS (P0 0 / P1 0 / P2 0 / P3 2)

## Evidence table

| # | Check | Method | Result |
|---|---|---|---|
| 1 | Scope | `git diff --stat f59940e5..d64d6714` | 5 files: `config/presets/print_model_readiness_ivn.json`, `ivn/print_model.py`, `prosthetic_step.py`, `prosthetic_panel.py`, `tests/test_v2_190_wire_print_readiness.py`. `tests/contracts/` 0 edits; Slice B 0 edits. `slicer/ImplantVN/tests/test_prosthetic_step.py` is allowed but not touched. PASS |
| 2 | Preset loader fail-closed + F06 zero-echo | Independent probe with 27 malformed payloads + 5 bad paths. Each payload and the temp directory name held the sentinel `ZZSECRETZZ` | All 32 raise `ProstheticStepError`. No message echoes the sentinel, the file path, or any raw value. Cases covered: missing file, non-UTF-8, bad JSON, top-level array, `NaN`, `Infinity`, `1e999` (overflows to `inf`, caught by `isfinite`), `10**400` int, `bool` param, string param, negative value, zero wall, `requires_doctor_confirmation` set to `false` or `1`, missing or extra root key, missing or extra param, wrong `evidence_tier` / `review_mode` / `status_label`, non-ASCII / newline+HTML / empty / 65-char `preset_source`, blank disclaimer, duplicate key, `parameters` as a list, path given as `None` / `True` / `int`. Messages name only schema key names from the fixed frozensets. PASS |
| 3 | `PrintModel` fields | Read `ivn/print_model.py:53-57` | 5 new fields, all `Optional[...] = None` and placed after the existing defaulted fields, so the old constructors still work. `dataclasses.replace` works (probe). PASS |
| 4 | `z_base_local` / drain transform | Read `ivn/print_model.py:715-727` plus a hand derivation | `z_base_local` is taken from `shell.vertices` **before** `_finish`. `local_to_lps` = [R \| R·origin + t]. Grid vertex `idx·s` maps to `R(idx·s + origin) + t`. `drain_pt = frames.apply(local_to_lps, [[ic·s, jc·s, z_base_local]])[0]`, so `origin` is applied once only (no double offset). `n_plate = frame[:3,2]` is the local +z axis, and the base is at min-z, which matches the evaluator's `-n_hat` base convention. PASS |
| 5 | Ray prefilter in `evaluate_hollow_print_readiness` | `git diff` of `ivn/print_model.py` | Not changed. No prefilter was added, so no equivalence proof is needed. PASS (N/A) |
| 6 | SE(3) 1000 mm invariance | Independent probe: open dome-like IOS surface (40×20 grid), run at identity and at random proper `SO(3)` + `(1000,-1000,1000)` | Both return `type is PrintModel`. `valid_drain_hole_count` = 1 / 1. `overall_status` = PASS / PASS, `failed_checks` = () / (). Base area 425.99723 vs 425.99723 mm². Planarity 0.271584 vs 0.271584 mm. Min wall 1.860637 vs 1.860637 mm. `base_face_count` 13619/13619; cavities 1/1, vented 1/1. `n_plate` rotates as `R·n` and `drain_center` as `R·p + t` (atol 1e-6 / 1e-4). PASS |
| 7 | Py3.9 AST | `ast.parse(..., feature_version=(3, 9))` on all 4 modified/created `.py` files | Clean. PASS |
| 8 | Exception wrapping | Read `prosthetic_step.py:832-879` | `PrintModelError`/`MeshError` from `hollow_print_model` and from `evaluate_hollow_print_readiness` are wrapped into a fixed-text `ProstheticStepError` `from None` (zero-echo). `evaluate_hollow_print_readiness` raises only `PrintModelError` (13 sites). Missing plate/drain metadata fails closed. A wrapped error never yields PASS. PASS |
| 9 | Panel `_finish_print` | Read `prosthetic_panel.py:348-395` | Staleness guards unchanged (`future.done()`, `current_step != 6`, `_input_key() != _inputs`). `"Euler {t.euler_characteristic}"` kept. Shows `overall_status`, `failed_checks`, `preset_source` and `requires_doctor_confirmation`. Non-PASS uses `_ERR_STYLE`; PASS uses `_WARN_STYLE`; `_OK_STYLE` is never used. Draft node goes through `_publish_draft` (`SetSaveWithScene(False)` on node and display, plus the `ImplantVN.Provenance` attribute) and then gets `ImplantVN.PrintReadinessStatus` / `ImplantVN.PresetSource`. No `ReviewGraph` access. PASS |
| 10 | `.venv` pytest | `pytest -q -n 4 tests/test_v2_190_wire_print_readiness.py tests/test_v2_40_panel_regressions.py slicer/ImplantVN/tests/test_prosthetic_step.py` | **50 passed, 1 skipped**, 74.08 s |
| 11 | PythonSlicer 3.9.10 pytest | `PythonSlicer -m pytest -q -o addopts="" tests/test_v2_190_wire_print_readiness.py slicer/ImplantVN/tests/test_prosthetic_step.py` (UTF-8 env) | **35 passed**, 61.66 s |

Verification level: synthetic meshes in `.venv` and PythonSlicer (headless pytest). This audit did not open the Slicer GUI or run on `real_lower`/`real_upper`. No Windows run, no clinical acceptance.

## Findings

### P3-1: Preset default path is resolved by repo-layout depth from the Slicer module
`slicer/ImplantVN/ImplantVNLib/logic/prosthetic_step.py:665-667`. `DEFAULT_PRINT_READINESS_PRESET = Path(__file__).resolve().parents[4] / "config" / ...`. In a packaged Slicer extension where `config/` is not four levels above `ImplantVNLib/logic/`, the loader fails closed (safe), but the print-model button would always reject. The existing precedent `ivn/prosthetic.py:30` anchors on the `ivn` package (`parents[1]`), and that anchor is consistent with how the `ivn` package itself is found. Suggested fix: anchor via `ivn.__file__` or reuse the `ivn.prosthetic` preset directory. This is not a safety issue.

### P3-2: Panel QC tests sit outside the Slicer test module
The panel QC-branch coverage (FAIL → not `_OK_STYLE`, MRML attributes, wrapped-error `_ERR_STYLE`, `ReviewGraph` invariance) is in `tests/test_v2_190_wire_print_readiness.py:316-413` with a mock node. `slicer/ImplantVN/tests/test_prosthetic_step.py` was not extended. The coverage is adequate. This is only a note for the next real-case GUI pass (`real_lower`/`real_upper`), which is still outstanding before clinical claims.

## Not modified by auditor
No `ivn/`, `slicer/`, `config/` or `tests/` files were edited. The only file written is this report, and it is not committed. Probe scripts are in `/tmp/aud190/`, outside the repo.
