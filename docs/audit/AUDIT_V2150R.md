VERDICT: FAIL
Audited Commit SHA: 72c01211
P0: 0 | P1: 2 | P2: 1 | P3: 0

**Hold merge.** R2 (`72c01211`, inspected in `AUDIT-V2150` HEAD `c76f00de` which adds only `docs/audit/AUDIT_V2150.md`) cleanly closes 6 of 8 `AUDIT_V2150` findings (#3–#8), passes 59/59 tests on both runtimes, and passes all static/WP gates with 0 contract edits. However, two P1 defects remain open in `#134 ReviewGraph` validation and the local F06 identifier supplement (including Vietnamese false-positive regressions), plus one P2 SE(3) normal sign-flip edge case on vertical planes.

## Closure Matrix (`AUDIT_V2150` → R2 `72c01211`)

| Prior Finding | Status | Notes |
|---|---|---|
| #1 (P1) Invalid `#134` `ReviewGraph` accepted | **PARTIAL → OPEN (P1-1)** | Original reproducers closed; extra `_AuditLogList.__dict__` keys, deleted `_AuditLogList.__delitem__`, non-descriptor class edits, invalid `_graph_nonce`, corrupt container entries, and key-mismatched artifacts still attach. |
| #2 (P1) Lowercase/glued F06 guard | **PARTIAL → OPEN (P1-2)** | `sitehu`/`sitehu_850` rejected without echo, but hardcoded `"sitehu"` + unanchored `hu<digit>` falsely rejects clean Vietnamese `khu_1`/`thu_2`/`phu_1`/`nhu_1` and leaves bare lowercase sibling HU suffixes uncovered. |
| #3 (P1) Undefined plane orientation 0° PASS | **CLOSED** (see P2-1) | Singular gap `s1 - s2 > 1e-9 * max(1, s0)` and both normal projection checks (`qc.py:904-914`, `step.py:360-370`) reject `diag(32,4,4)` and normals along L/A across poses. |
| #4 (P1) Missing/coincident cusps pass Spee | **CLOSED** | Same-side sagittal coincidence, cross-quadrant shared cusps, and null Spee with `n_pairs > 0` block PASS via `INSUFFICIENT_ARCH_LANDMARKS`. |
| #5 (P1) Rigid motion flips Spee verdict | **CLOSED** | Ambiguous anterior/posterior endpoint ties and equal opposite-sign extrema return `None` → consistent `FAIL` across poses; flat chords stay `0.0 mm`. |
| #6 (P1) Molar labeled `midline` dropped | **CLOSED** | `VALID_ARCH_SIDES` restricted to `{"left", "right"}` (`qc.py:98`); FDI quadrant-to-side mismatch rejected unconditionally (`qc.py:395-397`, `step.py:625-635`). |
| #7 (P1) Reversed directed midline passes 0° | **CLOSED** | Arch-consistent `v_s` sign enforced for maxilla (`v_s > 1e-9`) and mandible (`v_s < -1e-9`) before unsigned cant (`qc.py:861-864`, `step.py:325-328`). |
| #8 (P2) Hardcoded ±20 mm Spee bounds | **CLOSED** | Removed in `qc.py:446-451` and `step.py:581-586`; finite + `min <= max` preserved. |

## Open Findings

1. **P1-1 · Incomplete `#134` `ReviewGraph` & `_AuditLogList` pinning/field validation (`slicer/ImplantVN/ImplantVNLib/logic/occlusal_plane_symmetry_step.py:68-83,821-856`).**
   - `_AuditLogList` raw `__dict__` check (`step.py:848-854`) verifies plain `str` keys and `log_raw.get("_owner") is graph`, but omits exact key-set equality (`set(log_raw.keys()) == {"_owner"}`). Setting `g._log_entries.extra = "poison"` returns `PASS, review_graph_attached=True` (reproduced `.venv` 3.14.6).
   - Class/MRO namespace check (`step.py:827-836`) iterates only current `vars(base)` entries and flags only descriptors, missing deletions and non-descriptor injections: `del _AuditLogList.__delitem__`, `_AuditLogList.nondesc = NonDescCall()`, and `ReviewGraph.nondesc = NonDescCall()` all return `PASS, review_graph_attached=True`. It also never verifies `list.__iter__`/`list.__len__` or inspects container elements via built-in `list` methods.
   - Outer-type-only field validation (`step.py:844-856`) accepts invalid non-container and container values as attached: `g._graph_nonce = ""` or `"Patient: John Doe"` (no 32-char lowercase hex check matching `ivn/review.py:245`), `g._log_entries.append("not_a_dict")`, `g._events.append("not_a_dict")`, `g._retired_decision_seals.add(123)`, `g._version_bump_ns[123] = "bad"`, `g._artifact_specs[123] = "bad"`, `g._chain_bindings["bad"] = "bad"`, and `g.a["other"] = Artifact("cbct_input", "cbct")` (key/ID mismatch).
   - *Fix*: Pin exact non-builtin class namespaces (detect deletions, non-descriptor edits, and `_AuditLogList.__iter__`/`__len__` vs `list`), require `set(log_raw.keys()) == {"_owner"}`, validate `_graph_nonce` format (32 lowercase hex), and validate container item types/key consistency (using `list.__iter__`/`list.__len__` on `_log_entries`). Genuine `ReviewGraph` and Python 3.9.10 `object.__getattribute__`/`list.__getattribute__` compatibility already work.

2. **P1-2 · Local `_has_glued_f06` falsely rejects clean Vietnamese identifiers and overfits `"sitehu"` (`ivn/occlusal_plane_symmetry_qc.py:141-162`, `slicer/ImplantVN/ImplantVNLib/logic/occlusal_plane_symmetry_step.py:137-146`).**
   - `_has_glued_f06` strips separators and tests `any(f"hu{digit}" in compact for digit in "0123456789")` without syllable/token boundaries. Reproduced `.venv` 3.14.6 false positives: clean Vietnamese identifiers `khu_1`, `thu_2`, `phu_1`, and `nhu_1` are all rejected with `F06_DENSITY_CLAIM_DETECTED` at `landmark_id`, `case_id`, and `case_tag`.
   - `_has_glued_f06` hardcodes only the literal `"sitehu"` from `AUDIT_V2150.md` instead of generalizing lowercase glued-HU suffix handling (upstream `ivn/phi_f06_guard.py:593` uses case-sensitive `(?-i:(?<=[a-z])(?:Hu|Gv)...)`), leaving bare lowercase glued-HU siblings without digits (e.g., `jawhu`, `cresthu`, `jawhu_mean`) uncovered by `_has_glued_f06`. Confirmed zero echoing (`F06_ECHOES: []`) on all rejected hostile inputs.
   - *Fix*: Replace the unanchored `hu<digit>` substring rule with boundary-aware/lexicon-safe F06 detection (ideally fixing or aligning with shared `ivn/phi_f06_guard.py` when scope permits) and add explicit Vietnamese non-F06 regression controls (`khu_1`, `thu_2`, `phu_1`, `nhu_1`, `Răng_16_đỉnh_múi`) plus sibling lowercase glued-HU negative tests (`jawhu`, `jawhu_850`, `sitehu`).

3. **P2-1 · Vertical diagonal occlusal plane flips normal and signed cant/pitch by 180° under SE(3) rotation (`ivn/occlusal_plane_symmetry_qc.py:904-920`, `slicer/ImplantVN/ImplantVNLib/logic/occlusal_plane_symmetry_step.py:360-375`).**
   - A planar vertical arch with diagonal normal `n_las = (1/√2, 1/√2, 0)` passes both `hypot(vt[2, 0], vt[2, 2]) > 1e-9` and `hypot(vt[2, 1], vt[2, 2]) > 1e-9`. Under SE(3) rotation, roundoff flips `n_las[2]` across `0.0`, so `if n_las[2] < 0.0: n_las = -n_las` flips `signed_occlusal_cant_deg` between `-90.0°` and `+90.0°` (reproduced `.venv` 3.14.6: `[('PASS', 90.0, -90.0), ('PASS', 90.0, 90.0)]` under `max_cant=90, max_pitch=90`).
   - *Fix*: Reject normals with `abs(vt[2, 2]) <= _GEOMETRY_EPS` (undefined superior hemisphere orientation) or apply a pose-invariant tie-break.

## Verification Summary

- **Git & Scope**: `git diff --stat main...72c01211` touches 4 files (`qc.py`, `step.py`, `test_v2_150...py`, `V2-150_DONE.md`); `git diff --stat main...HEAD -- tests/contracts/` is empty (0 contract edits); `git diff --check main...HEAD` clean.
- **Static & WP Gates**: Python 3.9.10 native `ast.parse` via `PythonSlicer` passed (3/3 changed `.py`); `scripts/check_portability.py ivn slicer scripts` (0 violations); `scripts/check_windows_readiness.py ivn slicer scripts` (318 files, 0 findings); `scripts/check_wp_gate.py --wp V2-150 --base main` (OK).
- **Dual-Runtime Pytest** (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, both demo bundle env vars pointing to `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, both resolving `ivn.__file__` to `AUDIT-V2150/ivn/__init__.py`):
  - `.venv` Python 3.14.6 (`-q -n 1`): **59 passed in 18.67s** (0 skipped).
  - Headless `PythonSlicer` 3.9.10 (cached uv archive `pytest 8.4.2`, zero installs; `-q` serial because `pytest-xdist` was not present in cached uv archives/wheels): **59 passed in 30.90s** (0 skipped).
- **Verification Tier**: **Synthetic + local headless demo smoke only** (`real_lower` and `real_upper` via `get_real_bundle` inside the 59-test suite). No Slicer GUI, Windows workstation, or clinical acceptance validation was performed.
