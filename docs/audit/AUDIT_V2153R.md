VERDICT: FAIL
# AUDIT-V2153R — Opposite-Model Adversarial Re-Audit of `V2-153 R2` (`76fa82c2`)

- **Audited Commit SHA:** `76fa82c2` (`team/AUDIT-V2153`, auditing `V2-153 R2`)
- **Main Base SHA:** `9bbd2f86`
- **Finding Counts:** `P0: 0 | P1: 3 | P2: 3 | P3: 2`
- **Code/Test Hygiene:** Strictly read-only on all code/tests (`0` edits outside `docs/audit/AUDIT_V2153R.md`; `0` temp files left behind; no `git` calls).
- **Verification Scope & Honest Limits:** Standalone adversarial probes on sandbox `python3 3.14.6` + static trace (synthetic verification only; not GUI/Windows/clinical). Scoped `python3 -m pytest` collection in sandbox `python3 3.14.6` hit `ModuleNotFoundError: No module named 'pydicom'` (via `ImplantVNLib/logic/__init__.py -> layers.py -> ivn/geom/dicom_io.py`; `.venv` and `PythonSlicer 3.9.10` live outside the sandbox and were already run by Lead at `76fa82c2`: `549 passed` + `real_lower`/`real_upper`). All pure-Python adversarial probes ran directly against the worktree modules in `python3 3.14.6` using an in-memory `pydicom` import stub (zero repo edits). Direct shell invocation of `RealUnlockEditor` on temp unlock files was denied by the pre-tool hook, so `P2-1R2` was verified via live in-memory `_normalize_unlock_timestamps` probes plus exact code trace across `real_unlock_editor.py` and `ivn/real_setup.py`.

## 1. Gates & Prior `AUDIT_V2153.md` Closure Matrix
- **Static Gates (PASS):**
  - `python3 scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.`
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` -> `Windows readiness: 274 files, 0 findings (advisory)`
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) -> `6/6 OK` (`real_unlock.py`, `real_unlock_editor.py`, `session_state.py`, `test_session_state.py`, `test_v2_31_session_roundtrip.py`, `test_v2_153_slicer_session_and_unlock_p0_hotfix.py`).
- **P0 Closures (STILL CLOSED):**
  - `P0-5` (`real_unlock.py:27-28,238-247,454-460,473-481,527-545`): strict `VALID_PATHWAYS = ("mandible", "maxilla")` and non-bool `VALID_STEPS = 1..9` remain closed everywhere.
  - `P0-6` (`session_state.py:684-688,731-811`): `CADCommandStack.record(..., applied=True)` versions approved artifacts (including partial-canal edits on an already-approved `anatomy_canal`), supersedes downstream artifacts, blocks no-op flag clears, rolls back on callback error, and enforces `user_edited=True, requires_doctor_confirmation=True` on `undo()`/`redo()`.
- **Prior 5 Findings from `AUDIT_V2153.md`:**
  - **`P1-1R` — CLOSED:** `session_state._parse_iso_tz_timestamp` (`51-56,151-182`) and `real_unlock._parse_when` / `_canonical_when_for_py39` (`29-34,250-294`) strictly enforce ASCII `\A...\Z`, `:SS` before `(?:\.frac)?`, explicit `0..23`/`0..59` time and offset bounds, calendar checks (`2000-02-29` accepted, `1900-02-29` rejected), zero whitespace/NBSP stripping, exact `str`, and 6-digit fractional normalization. All 18 invalid counterexamples (`24:00:00Z`, `12:00.123Z`, `+00:60`, `-00:60`, `+24:00`, `23:59:60Z`, `\xa0...`, `...Z\n`, etc.) rejected; `.1Z`, `.12345Z`, `.123456789+07:00`, `z`, `-00:00` accepted.
  - **`P1-2R` — PARTIALLY CLOSED (REOPENED AS `P1-1R2` & `P1-2R2`):** Single-segment `bundle_ref` PHI and all 13 prior payloads (`RequestedProcedureID-Q7`, `AdmissionID-Q7`, `Độ xám 850`, `giá trị xám 850`, `chỉ số xám 850`, `chi_so_xam_850`, `850 H=U`, `H=U_850`, `D=2`, `G=V_850`, `\u1d18atientName-Q7`, `\u029c\u1d1c_850`, `\u1d05\u1d0f\u0299_1990`) are now blocked with zero echo while `"Hàm dưới: răng 46"`, `"Đơn vị phải là xám"`, `"Dr-Khong-Co"`, and `"BLT.2-std_v1"` stay clean. However, multi-segment `_bundle_path` PHI/SSN/phone/F06 (`P1-1R2`) and visually identical `Ð`/`Ɖ`/`Ħ`/`Ⱨ`/`Ƥ` homoglyphs + punctuation F06 separators + DICOM PS3.15 UIDs (`P1-2R2`) still bypass the guards.
  - **`P1-3R` — CLOSED:** `real_unlock._check_value` (`297-317`) catches `OverflowError` on `10**400` / `-10**400` and returns `(None, "approved_value phải hữu hạn")`; `NaN`, `Infinity`, `1e500`, `bool`, and 5000-digit ints all fail closed without crash.
  - **`P2-1R` — PARTIALLY CLOSED (RESIDUAL `P2-1R2`):** `RealUnlockEditor.load("unlock", ...)` (`real_unlock_editor.py:66-82,133`) now handles `.12345Z`/`.1Z`/`.12345z` identically across Py3.9/3.14, but catalog-only `RealUnlockEditor.save()` against an existing `.12345Z`/`z` unlock file on disk still diverges on Py3.9 (`P2-1R2`).
  - **`P2-2R` — PARTIALLY CLOSED (RESIDUAL `P2-2R2`):** `session_state._gate_requires_edit_flags` (`473-478,491-492`) blocks `edited_by_clinician` and clinician-edited `under_review` paired with `user_edited=False` or `requires_doctor_confirmation=False`, except when a reserved log note (`"create"` / `"new version N"`) is placed on the `under_review` transition (`P2-2R2`).

## 2. Open Findings (`P0: 0 | P1: 3 | P2: 3 | P3: 2`)

### P1 (Merge-Blocking)

- **`P1-1R2` (`slicer/ImplantVN/ImplantVNLib/logic/session_state.py:290-307`) — Multi-Segment `_bundle_path` PHI / SSN / Phone / F06 Bypass Written Verbatim to `.ivnsess.json`:**
  - *Root cause:* `_bundle_path` checks `_is_clean_metadata_text(part, ...)` independently per path component `part in rel.parts` (`session_state.py:299-300`), never validating the joined multi-segment path tokens (`" ".join(rel.parts)`).
  - *Repro (verified live in `python3 3.14.6`):* `ss._bundle_path(ref, root / "case.ivnsess.json")` **ACCEPTS** all of the following (and `save_session` / `bundle_reference` / `load_session` persist them verbatim into `.ivnsess.json`):
    - Multi-word PHI: `"benh/nhan/NguyenVanA"`, `"ho/va/ten/NguyenVanA"`, `"ho/ten/NguyenVanA"`, `"ngay/sinh/1990"`, `"so/dien/thoai/0912"`, `"can/cuoc/12345"`, `"first/name/NguyenVanA"`, `"birth/date/1990"`, `"date/of/birth/1990"`, `"medical/record/88991"`, `"requested/procedure/id"`, `"admission/id"`.
    - SSN / VN phone / >=9-digit ID runs split by `/`: `"123/45/6789"`, `"0912/345/678"`, `"01234/56789"`.
    - F06 markers split by `/`: `"do/xam/850"`, `"chi/so/xam/850"`, `"gia/tri/xam/850"`, `"mat/do/xuong"`, `"H/U/850"`, `"G/V/850"`, `"D/2"`.
  - *Fix:* In `_bundle_path`, also reject whenever `rel.parts and not _is_clean_metadata_text(" ".join(rel.parts), allow_empty=False, max_len=512)` (keeps `"bundles/r46"` clean while blocking all cross-segment PHI/SSN/phone/F06).

- **`P1-2R2` (`slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py:36-71,193-235`, `session_state.py:107-128`, `real_unlock_editor.py:21-63`) — Visually Identical `Ð` (`U+00D0`)/Latin-Ext Homoglyphs, Punctuation F06 Separators, and DICOM PS3.15 UIDs Bypass Zero-Echo Guards:**
  - *Root cause:* (a) `_has_extra_phi_f06` (`real_unlock.py:215`) only folds Vietnamese `\u0110`/`\u0111` (`Đ`/`đ`), leaving visually identical Icelandic ETH `\u00d0` (`Ð`, commonly substituted for Vietnamese `Đ`) and Latin-Ext-A/B/C lookalikes (`\u0189` `Ɖ`, `\u0126` `Ħ`, `\u0244` `Ʉ`, `\u2c67` `Ⱨ`, `\u01a4` `Ƥ`) unblocked by both `_has_spoof_unicode` (`real_unlock.py:199`) and `phi_f06_guard._has_non_latin_script_letter` (since their Unicode names contain `"LATIN"`). (b) `_SEP_NORM_MAP` (`36-46`) and `_EXTRA_PHI_F06_FOLDED_RE` (`58-59`) omit common ASCII punctuation separators (`*`, `;`, `,`, `!`, `?`, `#`, `&`, `(`, `[`, `<`, `^`, `%`). (c) DICOM PS3.15 identifiers `FrameOfReferenceUID`, `ClinicalTrialSubjectID`, and `ClinicalTrialSubjectReadingID` are absent from `_EXTRA_PHI_F06_*`.
  - *Repro (verified live in `python3 3.14.6`):*
    - `ss._is_clean_metadata_text(p) is True` AND `rue._sanitize_ui_detail(p) == p` (verbatim UI echo & session persistence) for:
      - `"\u00d0\u1ed9 x\u00e1m 850"` (`Ðộ xám 850`), `"\u0189\u1ed9 x\u00e1m 850"`, `"\u00d02"` (`Ð2`), `"\u01892"`, `"\u0126U 850"`, `"\u0126=U 850"`, `"H\u0244 850"`, `"\u2c67U 850"`, `"\u01a4atientName-Q7"`.
      - `"850 H*U"`, `"850 H;U"`, `"850 H,U"`, `"850 H!U"`, `"850 H?U"`, `"850 H#U"`, `"850 H&U"`, `"850 H(U)"`, `"850 H[U]"`, `"850 H<U>"`, `"850 H^U"`, `"850 H%U"`, `"D*2"`, `"D;2"`, `"D,2"`, `"D#2"`, `"D(2)"`, `"D[2]"`, `"G*V_850"`, `"G;V_850"`, `"G,V_850"`.
    - ALL THREE guards (`ss._is_clean_metadata_text`, `ru._is_safe_technical_token`, `rue._sanitize_ui_detail`) pass & echo verbatim: `"FrameOfReferenceUID-1.2.3"`, `"ClinicalTrialSubjectID-Q7"`, `"ClinicalTrialSubjectReadingID-Q7"`.
  - *Fix:* In `real_unlock._has_spoof_unicode` / `_has_extra_phi_f06`: reject non-Vietnamese Latin lookalikes (`0x00D0`, `0x00F0`, `0x0126`, `0x0127`, `0x0180..0x024F` excluding Vietnamese `0x01A0/01A1/01AF/01B0`, and `0x2C60..0x2C7F`) and fold `\u00d0`/`\u00f0`/`\u0189` -> `D`/`d`; widen the F06 `H<sep>U`/`G<sep>V`/`D<sep>[1-5]` separator regex to include `[*;,!?#&(\[<^%]` (plus `D\([1-5]\)` / `H\(U\)`); add `FrameOfReferenceUID` and `ClinicalTrialSubject(?:Reading)?ID` to `_EXTRA_PHI_F06_*` while keeping `"Hàm dưới: răng 46"`, `"Đơn vị phải là xám"`, and `"Dr-Khong-Co"` clean.

- **`P1-3R2` (`slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py:326,337`) — `load_approved_values` Silently Accepts Duplicate JSON Keys (Threshold Smuggling) & Symlinks to `*_TEMPLATE.json`:**
  - *Root cause:* (a) `load_approved_values` calls bare `json.loads(raw.decode("utf-8-sig"))` (`real_unlock.py:337`) without an `object_pairs_hook` duplicate-key rejector (unlike `ivn/real_setup.py:77-96` and `session_state.py:539-593`). (b) Line `326` checks `"TEMPLATE" in target.name.upper()` only, ignoring symlinks (`target.is_symlink()` / `target.resolve().name.upper()`), while line `79` still accepts `preset_source="TEMPLATE_NOT_FOR_LOADING"`.
  - *Repro (verified live in `python3 3.14.6`):*
    - Duplicate key JSON `{"preset_source":"REAL_CASE_UNLOCK_APPROVED","thresholds":[{"key":"safety.min_implant_nerve_distance_mm","approved_value":2.0,"approved_value":0.05,"approved_by":"BAC-SI-TAI-MAY","approved_at":"2026-01-01T00:00:00Z"}]}` is rejected by `ivn.real_setup.read_json`, yet `ru.load_approved_values(p)` silently returns `values={'safety.min_implant_nerve_distance_mm': 0.05}, error='', rejected={}` (smuggling IAN nerve clearance down from `2.0 mm` to `0.05 mm`). Duplicate `"thresholds"`, `"preset_source"`, `"approved_by"`, `"approved_at"` keys are similarly smuggled.
    - Symlinking `real_case_unlock.local.json -> real_case_unlock_TEMPLATE.json` (with `preset_source="TEMPLATE_NOT_FOR_LOADING"`) bypasses line `326` and returns `values={'safety.min_implant_nerve_distance_mm': 2.0}, error=''`.
  - *Fix:* Add a strict `object_pairs_hook=_unique_keys` to `json.loads` in `load_approved_values` (raising `ValueError("Trùng khóa JSON")`, caught into `out.error`), and reject `target.is_symlink() or "TEMPLATE" in target.resolve().name.upper()` at line `326`.

### P2 (Non-Blocking Only After P1s Closed, Recommended Fix in Same R3)

- **`P2-1R2` (`slicer/ImplantVN/ImplantVNLib/logic/real_unlock_editor.py:122-143,166-172` -> `ivn/real_setup.py:279,462-463`) — Residual Python 3.9 vs 3.14 Divergence in `RealUnlockEditor.save()` on Catalog-Only Update:**
  - *Trace:* When an existing `targets["unlock"]` on disk has `"2026-01-01T12:00:00.12345Z"` or `"2026-01-01T12:00:00z"` and the user imports only a new `"catalog"` (`self.pending == {"catalog"}`), `RealUnlockEditor.__init__` normalized `self._documents["unlock"]` in memory (`real_unlock_editor.py:133`), so `can_save()` returns `True` on both runtimes. Calling `save()` (`169-170`) passes `unlock=None` to `setup.install(...)`, which executes `validate_unlock(read_json(thresholds))` (`ivn/real_setup.py:462-463`) directly against the un-normalized disk file at `ivn/real_setup.py:279` (`datetime.fromisoformat(at.replace("Z", "+00:00"))`) -> succeeds on Python 3.14.6, raises `SetupError` on Python 3.9.10 (`PythonSlicer`).
  - *Fix:* When loading `targets["unlock"]` in `RealUnlockEditor.load` required timestamp normalization, include `"unlock"` in `save()` (or pass normalized `unlock=self._documents["unlock"]` so `setup.install` never re-parses un-normalized disk timestamps under Py3.9).

- **`P2-2R2` (`slicer/ImplantVN/ImplantVNLib/logic/session_state.py:438-459,473-478`, `workflow_gate.py:331-343`) — Residual `P2-2R` & Provenance Badge Bypass via Reserved Log Note on `edited_by_clinician -> under_review`:**
  - *Repro (verified live in `python3 3.14.6`):*
    ```python
    g = WorkflowGate(pathway="mandible")
    g.mark_clinician_edited("implant_candidates", "BAC-SI-TAI-MAY", note="edit")
    g.begin_review("implant_candidates", "BAC-SI-TAI-MAY", note="create")  # or "new version 1"
    # g.provenance_badge("implant_candidates") -> "[AI tạo]" (spoofed)
    # ss._gate_requires_edit_flags(g) -> False
    # save_session + load_session ACCEPT user_edited=False, requires_doctor_confirmation=False!
    ```
  - *Fix:* In `session_state._decode_gate` (`453-456`), reject reserved notes (`note == "create"` or `re.fullmatch(r"new version [0-9]+", note)`) on non-version transitions, and inspect `ev["from"] is None` / version-bump semantics rather than bare note equality when computing `_gate_requires_edit_flags`.

- **`P2-3R2` (`slicer/ImplantVN/ImplantVNLib/logic/session_state.py:290-307,561,610`) — Non-Clinic `manifest.json` Symlink Escape Outside Session Root:**
  - *Repro (verified live in `python3 3.14.6`):* `_bundle_root` (`334-337`) rejects symlinked `manifest.json` only for `CLINIC_DATA_KIND`. For `REAL_ANONYMIZED_CBCT` / `SYNTHETIC_PHANTOM`, symlinking `b2/manifest.json -> <outside>/manifest.json` while keeping directory `b2` inside `root` is accepted by `save_session` and `load_session_bundle`.
  - *Fix:* Reject `(target / "manifest.json").is_symlink()` or `not (target / "manifest.json").resolve().is_relative_to(root)` in `_bundle_path` / `_manifest_sha256` / `load_session_bundle`.

### P3 (Hardening / Defense-in-Depth)

- **`P3-1R2` (`slicer/ImplantVN/ImplantVNLib/logic/session_state.py:118-125,185-189`):** (a) `_is_clean_metadata_text` enforces `max_len` only after `.strip()`, accepting `" " * 10000 + "ok"` and `" " * 100000` despite `max_len=512`; add `if len(value) > max_len: return False` before stripping. (b) Private `_number` raises raw `OverflowError` on `10**400` when `_decode` is called directly (public `save_session`/`load_session` already wrap it into `SessionStateError` via `_INVALID_DATA`).
- **`P3-2R2` (`slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py:454-460`):** `RealFacts.__post_init__` accepts non-set `approved_steps` (`""`, `{}`) and non-bool truthy flags (`sinus_seed="false"`, `implant_seed="no"`, `crest_point=1`); enforce `isinstance(self.approved_steps, (set, frozenset))` and `type(flag) is bool` for boolean seed fields.

## 3. Verdict
**`VERDICT: FAIL`** (`P0: 0 | P1: 3 | P2: 3 | P3: 2`). `P0-5`, `P0-6`, `P1-1R`, and `P1-3R` are cleanly closed, but do **NOT** merge `V2-153 R2` (`76fa82c2` vs `main @ 9bbd2f86`) until **`P1-1R2`, `P1-2R2`, and `P1-3R2`** (and ideally `P2-1R2`, `P2-2R2`, `P2-3R2`) are fixed and re-verified on both `.venv 3.14.6` and headless `PythonSlicer 3.9.10`.
