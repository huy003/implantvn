VERDICT: PASS
# AUDIT-V2153R2 — Final Opposite-Model Adversarial Re-Audit of `V2-153 R3` (`b1cd8d41`)

- **Audited Commit SHA:** `b1cd8d41` (`team/AUDIT-V2153`, auditing `Carbon High`'s `V2-153 R3`)
- **Main Base SHA:** `f3cdd988`
- **Finding Counts:** `P0: 0 | P1: 0 | P2: 3 | P3: 2`
- **Code/Test Hygiene:** Strictly read-only on all code and tests (`0` edits outside `docs/audit/AUDIT_V2153R2.md`; `0` temp files left behind; `0` `git` commands or external path accesses).
- **Verification Scope & Honest Limits:** Synthetic & adversarial unit/probe verification in sandbox `python3 3.14.6` (using an in-memory `pydicom` stub for module collection; `246 passed, 2 deselected` on `tests/test_v2_153_slicer_session_and_unlock_p0_hotfix.py`, `slicer/ImplantVN/tests/test_session_state.py`, `slicer/ImplantVN/tests/test_real_unlock.py` where the 2 deselected tests require external `real_lower`/`real_upper` demo bundles outside `cwd`). Full `.venv 3.14.6` (`749 passed, 0 failed`), headless `PythonSlicer 3.9.10` (`real_lower`/`real_upper`, `RAN=15`), and `check_wp_gate` at `b1cd8d41` were already verified by Technical Lead (not workstation GUI or clinical validation).

## 1. Static Gates & Closure Matrix (`AUDIT_V2153R.md` — 8/8 CLOSED)

- **Static Gates (ALL PASS):**
  - `python3 scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.`
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` -> `Windows readiness: 274 files, 0 findings (advisory)`
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) -> `AST 3.9 OK: 7/7` (`real_unlock.py`, `real_unlock_editor.py`, `session_state.py`, `test_session_state.py`, `test_v2_31_session_roundtrip.py`, `test_real_unlock.py`, `test_v2_153_slicer_session_and_unlock_p0_hotfix.py`).
  - Scoped `pytest` (sandbox `python3 3.14.6` + in-memory `pydicom` stub) -> `246 passed, 2 deselected`.
- **Prior P0 & R1 Closures (STILL CLOSED):**
  - `P0-5` (`real_unlock.py:27-28,375-384,639-679,726-744`): strict `VALID_PATHWAYS = ("mandible", "maxilla")` and exact non-bool `VALID_STEPS = 1..9` remain closed everywhere.
  - `P0-6` (`session_state.py:733-894`): `CADCommandStack.record(..., applied=True)` invalidates approved artifacts, supersedes downstream, enforces `user_edited=True, requires_doctor_confirmation=True` on `record`/`undo`/`redo`, and rolls back atomically on errors.
  - `P1-1R` & `P1-3R` (`session_state.py:51-56,158-189`, `real_unlock.py:29-34,387-454`): all 30 tested ISO-8601 parity/boundary timestamps match Python 3.9 and 3.14 identically; `10**400` / `-10**400` fail closed without crash.
- **All 8 `AUDIT_V2153R.md` Closures (VERIFIED CLOSED):**
  1. **`P1-1R2` — CLOSED (`session_state.py:303-325`):** `_bundle_path` checks each path segment AND `" ".join(rel.parts)` AND `"_".join(rel.parts)` via `_is_clean_metadata_text`. Verified live: `"benh/nhan/NguyenVanA"`, `"123/45/6789"`, `"0912/345/678"`, `"do/xam/850"`, `"H/U/850"`, `"D/2"` plus 85+ additional multi-segment PHI/SSN/phone/F06/DICOM-UID paths are all rejected with zero echo, while `"."`, `"bundles/r46"`, `"cases/r16/v2"`, `"real_lower"`, `"real_upper"` pass cleanly.
  2. **`P1-2R2` — CLOSED (`real_unlock.py:35-188,310-372`, `session_state.py:31,105-136`, `real_unlock_editor.py:21-75`):** `_ALLOWED_VN_LM_CHARS` structurally blocks all non-Vietnamese/non-ASCII Unicode letters & combining marks (`Ð`, `Ɖ`, `Ħ`, `Ʉ`, `Ⱨ`, `Ƥ`, Cyrillic, Greek, IPA, small-caps, fullwidth); `_SEP_NORM_MAP` + `_F06_PUNCT_SEP` block all ASCII punctuation-split F06 (`"850 H*U"`, `"850 H;U"`, `"D*2"`, `"D(2)"`, `"G*V_850"`, etc.); `_EXTRA_DICOM_PS315_TAGS` blocks `FrameOfReferenceUID`, `ClinicalTrialSubjectID`, `ClinicalTrialSubjectReadingID`, and 48 more PS3.15 tags across all 3 guards. Verified live: `"Hàm dưới: răng 46"`, `"Đơn vị phải là xám"`, `"Tỉ lệ phải thuộc (0, 1]"`, `"Cần số nguyên ≥ 3"`, `"Dr-Khong-Co"`, `"BLT.2-std_v1"`, and 30+ clean Vietnamese setup/UI strings pass with zero false positives.
  3. **`P1-3R2` — CLOSED (`real_unlock.py:196,457-524,581-621`):** `_strict_json_loads` enforces unique JSON keys + rejects `NaN`/`Infinity`/`-Infinity`/`1e400` in both `load_approved_values` and `price_list_status`; `ACCEPTED_PRESET_SOURCES = ("REAL_CASE_UNLOCK_APPROVED",)` rejects `TEMPLATE_NOT_FOR_LOADING`; symlinks (including `real_case_unlock.local.json -> *_TEMPLATE.json`, symlinks to regular files, and dangling symlinks) are rejected with zero PHI/path echo across `load_approved_values`, `real_catalog_status`, and `price_list_status`.
  4. **`P2-1R2` — CLOSED (`real_unlock_editor.py:77-94,148-159,186-201`):** Catalog-only `RealUnlockEditor.save()` reads and normalizes disk `targets["unlock"]` timestamps (`.12345Z` -> `.123450Z`, `z` -> `Z`, tampered `24:00:00Z` -> `"invalid-iso"` rejected) before calling `setup.install`, ensuring Python 3.9/3.14 parity.
  5. **`P2-2R2` — CLOSED (`session_state.py:59,489-490,511-539`):** `_decode_gate` rejects reserved notes (`"create"`, `"new version N"`, `"upstream X vN"`) on non-version transitions; `_artifact_current_version_edited` / `_gate_requires_edit_flags` track forward version-bump provenance so reserved notes on `under_review`/`rejected` cannot clear `user_edited=True, requires_doctor_confirmation=True`. Complex 79-event workflow roundtrip (approvals + upstream redraft + AI restore + manual edits) verified live.
  6. **`P2-3R2` — CLOSED (`session_state.py:60,326-340,353-357,369-374,677-695`):** Symlinked `manifest.json`, `_BUNDLE_CORE_FILES`, directory components, `ref="."` files, and all `manifest["sha256"]` entries (e.g. `report.pdf`) are rejected across all 3 `DATA_KINDS`.
  7. **`P3-1R2` — CLOSED (`session_state.py:112-116,192-201`, `real_unlock_editor.py:26-38`):** Pre-strip `len(value) > max_len` and post-NFKC `len(nfkc) > max_len` (including `"\u2026" * 200` expansion) are enforced; `_number` catches `OverflowError` on direct `_number`/`_decode` calls with `10**400`.
  8. **`P3-2R2` — CLOSED (`real_unlock.py:639-657,677`):** `RealFacts.__post_init__` enforces strict `set`/`frozenset`, non-bool `int` in `1..9`, strict `bool`, and strict `str`, and `missing_for_step` re-invokes `facts.__post_init__()` to block post-construction mutation.

## 2. New Non-Blocking Findings (`P0: 0 | P1: 0 | P2: 3 | P3: 2`)

### P2 (Non-Blocking Follow-Up Recommended)

- **`P2-1R3` (`slicer/ImplantVN/ImplantVNLib/logic/session_state.py:839-846`) — `CADCommandStack.record(..., applied=True)` Skips `ReviewGraph` Versioning After an External Version Bump Into a Non-`edited_by_clinician` State:**
  - *Root cause:* Line `845` checks `if art.state == "approved" or art.version <= self._last_versions.get(aid, 0):`. If an external gate action advanced `art.version` above `self._last_versions[aid]` while leaving `art.state` in `"draft_ai"` (e.g., upstream `record_placement_edit("registration")` redrafting downstream `implant_candidates` to v2 `draft_ai`, or `record_ai_restore`), `"under_review"` (e.g., `record_placement_edit` followed by `begin_review` at v2), `"rejected"`, or `"superseded"`, then a direct `stack.record(new_pose, actor=ACTOR, applied=True)` does **not** bump a new `"edited_by_clinician"` version. Approved artifacts are still always invalidated and `user_edited=True, requires_doctor_confirmation=True` is still set, so safety gates remain intact, but provenance stays `[AI tạo]` on `draft_ai` or `under_review` stays at v2.
  - *Repro (verified live in `python3 3.14.6`):*
    ```python
    g = WorkflowGate("mandible")
    for s in range(1, 8):
        g.approve_step(s, actor="BAC-SI-TAI-MAY")
    stack = ss.CADCommandStack(ss.CADState(implant_pose=POSE_0), g)
    g.record_placement_edit("registration", "BAC-SI-TAI-MAY")  # redrafts implant_candidates -> v2 draft_ai
    stack.record(ss.CADState(implant_pose=POSE_1), actor="BAC-SI-TAI-MAY", applied=True)
    # Observed: g.graph.a["implant_candidates"] stays version=2, state="draft_ai", badge="[AI tạo]"
    # Same if g.record_ai_restore("implant_candidates", ACTOR) or g.begin_review(...) ran after v2.
    ```
  - *Fix:* Change `session_state.py:845` from `if art.state == "approved" or art.version <= self._last_versions.get(aid, 0):` to `if art.state != "edited_by_clinician" or art.version <= self._last_versions.get(aid, 0):`.

- **`P2-2R3` (`slicer/ImplantVN/ImplantVNLib/logic/real_unlock_editor.py:141,162`) — UI-vs-Loader Symlink Mismatch on Non-TEMPLATE Local Targets:**
  - *Root cause:* Line `141` rejects symlinks only when `"TEMPLATE" in self.sources[name].resolve().name.upper()`, whereas `real_unlock.load_approved_values` (`real_unlock.py:501`) and `real_unlock.real_catalog_status` (`real_unlock.py:585`) fail closed on **all** symlinks. When `targets["unlock"]` or `targets["catalog"]` is a symlink to a non-TEMPLATE file, `RealUnlockEditor` displays `"Hợp lệ"` across all checks while Slicer keeps Steps 4–9 locked, and selecting the symlink's target file cannot overwrite it because line `162` (`sources[name].resolve() != targets[name].resolve()`) evaluates `False` (`pending == set()`, `can_save() is False`).
  - *Repro (verified live in `python3 3.14.6`):* Symlink `local/real_case_unlock.local.json -> external_approved.json` and `local/real_catalog.local.json -> external_cat.json`. `RealUnlockEditor().checks()` reports all `"Hợp lệ"`, `load_approved_values()` returns `values={}, error="Từ chối nạp liên kết tượng trưng (symlink)..."`, `real_catalog_status()` returns `()`, and `ed.load("unlock", external_approved)` leaves `ed.pending == set()` and `ed.can_save() is False`.
  - *Fix:* Reject `self.sources[name].is_symlink()` in `RealUnlockEditor.load` when loading an existing target (or universally to match `real_unlock.py`), and treat `self.targets[name].is_symlink()` as requiring save (`pending.add(name)`) when importing a regular file.

- **`P2-3R3` (`slicer/ImplantVN/ImplantVNLib/logic/session_state.py:491-497`) — `_decode_gate` Does Not Check `assert_human_clinician` on `edited_by_clinician -> edited_by_clinician` Self-Transition Log Entries:**
  - *Root cause:* On line `495` (`elif new not in ("draft_ai", "edited_by_clinician"):`), an already-`edited_by_clinician` self-loop skips `graph.transition` and never runs `assert_human_clinician(actor)`. It cannot change artifact state/version or allow AI approval, but allows a tampered `.ivnsess.json` (with recomputed non-cryptographic `content_sha256`) to record `by: "agent-fake"` on an `edited_by_clinician` audit log entry.
  - *Repro (verified live in `python3 3.14.6`):* Append `{"t":"2026-01-01T00:00:00Z","artifact":"implant_candidates","from":"edited_by_clinician","to":"edited_by_clinician","by":"agent-fake","note":"tampered"}` after a clinician edit, recompute `content_sha256`, and call `ss.load_session(path)` -> accepted.
  - *Fix:* Add `elif new == "edited_by_clinician": assert_human_clinician(actor)` before line `497`.

### P3 (Hardening / Defense-in-Depth)

- **`P3-1R3` (`slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py:581-600`):** `real_catalog_status` checks `catalog_kind.upper().startswith("SYNTHETIC")`, `not_real_clinical_products`, and `is_symlink()`, but does not reject a hand-placed `IVN_REAL_CATALOG_FILE` carrying `is_template: true` / `TEMPLATE_PLACEHOLDER_NOT_CLINICAL` / non-prefix `catalog_kind: "MY_SYNTHETIC_DEMO"` / `"_extra": 1e400` when valid item geometries are present (`RealUnlockEditor` and `ivn.real_setup.install` already block all of these before installation).
- **`P3-2R3` (`slicer/ImplantVN/ImplantVNLib/logic/real_unlock.py:37-96,159`):** Exotic non-ASCII symbol separators (`×`, `°`, `→`, `«»`, `‘’`) and `+`/`@` digit separators (`"850 H×U"`, `"D×2"`, `"123+45+6789"`, `"0912+345+678"`), plus `>6`-dot stretches (`"D.......2"`, `"G.......V_850"`), fall outside `_SEP_NORM_MAP`, `_F06_PUNCT_SEP`, and the `{0,6}` quantifier.

## 3. Verdict
**`VERDICT: PASS`** (`P0: 0 | P1: 0 | P2: 3 | P3: 2`). All 8 findings from `AUDIT_V2153R.md` (`P1-1R2..P1-3R2`, `P2-1R2..P2-3R2`, `P3-1R2..P3-2R2`) and all prior `P0-5`, `P0-6`, `P1-1R`, and `P1-3R` closures are verified closed with zero P0/P1 findings remaining. `V2-153 R3` (`b1cd8d41` vs `main @ f3cdd988`) is **ready to merge**; `P2-1R3`, `P2-2R3`, and `P2-3R3` are cleanly scoped follow-up hardening items.
