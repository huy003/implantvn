# AUDIT — Wave 25 Slice 4 `#201 WIRE-PRIMARY-STABILITY-LOADING-QC`

- **Audited SHA:** `675276f4` (branch `team/WAVE25-WIRE-PRIM-STABILITY`)
- **Base `main` SHA:** `ff86e5dd` (`git merge-base HEAD ff86e5dd` = `ff86e5dd518a…`)
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · gpro2 Claude pool (independent, cross-ecosystem Step 5)
- **Date:** 2026-12-19
- **Scope:** `V2-155` → Step 7 `ImplantEditPanel` (`slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py`). Read-only audit; no code or tests modified; nothing committed.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 3**

Every Opus Step 2 override that applies to this slice holds: X-1, X-2, X-3/Trim 1, X-4, 201-1..201-5, and Trim 5. I checked each one by reading the code and by running an adversarial probe (84 of 85 probe checks pass; the one miss is pre-existing behaviour, see the log). The targeted pytest run is 278 passed, 0 failed, 0 skipped with the real bundles mounted.

The 3 P3 items are defense-in-depth or process notes. None changes a clinical verdict, F06 isolation, or fail-closed behaviour.

---

## Findings

| ID | Sev | Location | Finding | Recommendation |
|---|---|---|---|---|
| F-1 | P3 | `slicer/ImplantVN/ImplantVNLib/logic/primary_stability_loading_step.py:1184-1220` | **No explicit inode/device TOCTOU comparison.** The loader does `lstat` → `resolve(strict)` + `lstat` → `os.open(O_NOFOLLOW)` → `fstat` (regular file, ≤65536 B), but it never compares `st_ino`/`st_dev` between the pre-open `lstat` and the post-open `fstat`. A parent-directory swap between the chain walk and `open()` is therefore not detected. Mitigations already in place: `O_NOFOLLOW` covers the leaf, `fstat` re-checks `S_ISREG` and size, the read is byte-capped, and the full schema is validated afterwards. Context: the `#197` gold reference (`crown_implant_ratio_step.py`) also has no `st_ino` check, and the Step 4 implementer brief did not require one; only this audit brief lists it. | Optional hardening: add `(lst.st_dev, lst.st_ino) == (fst.st_dev, fst.st_ino)` → `INVALID_FILE_DESCRIPTOR`, and port it to all preset loaders together later. |
| F-2 | P3 | `tests/test_v2_201_wire_primary_stability_loading_qc.py:1225-1228` | **The real-bundle test silently `pytest.skip`s when the bundle is not mounted.** With `IVN_EXTERNAL_SAMPLES_DIR` unset, both `real_lower`/`real_upper` cases skip and the targeted run reports green (with 2 `test_real_implant_scene` env failures). AGENTS.md §2.1 makes the 2 cases mandatory. The test also exercises the **adapter** with a synthetic pose offset from the mesh centroid (`:1233-1236`), not the Slicer UI under `PythonSlicer`. | Lead: before merge, require `REAL_CASES:` evidence with `PythonSlicer` on both cases (AGENTS.md §4), plus the mailbox/`check_wp_gate.py` record. Both are outside this slice's 4-file allowlist, so this is not an implementer defect. |
| F-3 | P3 | `slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py:444-451`, `:357-363` | **A bare `object.__new__(ImplantEditPanel)` instance raises `AttributeError('editor')` on `dispose()`**, because `_drop_editor` reads `self.editor` and there is no class-level `editor = None`. This is **pre-existing** at `ff86e5dd` (the base `dispose()` calls `_drop_editor()` first). The new `getattr` guards on `_autoplan_timer`/`_autoplan_future` make it slightly more robust, not less. All new stability methods are bare-safe (probe `bare_instance_safe` PASS). | No action for #201. A follow-up could add a class-level `editor = None`. |

No P0, P1, or P2 findings.

---

## Checklist verification (code-read + runtime)

### 1. SHA and diff hygiene — PASS
- `git rev-parse --short HEAD` → `675276f4`. The worktree is clean (`git status --short` is empty).
- `git diff --stat ff86e5dd..HEAD`: exactly 4 files.
  - `config/presets/primary_stability_loading_qc_ivn.json` (+28)
  - `logic/primary_stability_loading_step.py` (+823)
  - `ui/implant_edit.py` (+255/−4)
  - `tests/test_v2_201_…` (+1282)
- **Trim 1:** the diff hunk starts at `@@ -914,3 +914,826 @@` and is append-only. The probe compares `git show ff86e5dd:…` line by line against HEAD lines 1–916: **identical (916 lines)**. Line 912 `_JSON_DUMPS` is untouched.
- `tests/contracts/`: 0 files changed.
- `"import re"` and `"re.compile"` are absent from the step file (raw substring check). No imported name starts with lowercase `re` (X-4). There are no relative imports and no slicer/vtk/qt/pydicom imports in the step file.
- Py3.9 AST (`feature_version=(3,9)`) parses cleanly on all 3 `.py` files.

### 2. Hardened zero-echo preset loader and PHI/F06 guard (X-1, X-2) — PASS (F-1 is P3)
- `parents[4]` → `<repo>/config/presets/primary_stability_loading_qc_ivn.json` (`:940-942`; probe confirms the resolved path).
- **Symlink and junction handling:**
  - Lexical walk of the parent chain plus the leaf, for both relative and anchored paths (`:1152-1177`).
  - `is_symlink`, `os.path.isjunction`, `S_ISLNK`, and Windows reparse tags `0xA000000C` and `0xA0000003` (`:1134-1149`).
  - darwin `/var`, `/tmp`, `/etc` are exempt (`:1130-1131`).
  - The resolved leaf is re-checked with `lstat` (`:1197-1209`).
- **Open and read:** `O_NOFOLLOW` (`:1211`), `fstat` `S_ISREG` + size ≤ 65536 (`:1218-1220`), and a byte-capped read loop (`:1221-1230`).
- `_JSON_LOADS = json.loads` is bound at module load (`:935`) and called with `parse_constant` + `object_pairs_hook` (`:1271-1275`). The monkeypatch of `json.loads`, the upstream evaluator, and `validate_clean_identifier` has no effect (test `:1193-1215`).
- **Exact key sets:** 11 top-level keys (`:949-963`, `:1283`), 3 `assumptions` keys (`:964-970`, `:1313`), and the 10 `_THRESHOLDS_FIELDS` parameters (`:1326`).
- **Exact types:**
  - `min_splinted_implant_count` must be `type is int` (`:1093`). The probe shows `True` → `INVALID_INT_PARAMETER` and `4.0` → `INVALID_INT_PARAMETER`.
  - Both allow-flags must be `type is bool` (`:1102`). The probe shows `0` → `INVALID_BOOL_PARAMETER` and `"false"` → `INVALID_BOOL_PARAMETER`.
- **Path types:**
  - A `bytes` path → `INVALID_PRESET_PATH`.
  - A `PathLike` returning bytes → `EMPTY_PRESET_PATH`. It is rejected without echoing the path.
  - A directory or FIFO → `NOT_REGULAR_FILE`.
- **Zero echo:** a missing file named `SECRET_PATIENT_…` gives `UNREADABLE_PRESET_FILE` with no echo. An extra key `extra_SECRETPHI` gives `INVALID_TOP_LEVEL_KEYS` with no echo.
- **Static codes:** the AST sweep finds **0** `raise` statements without `from None` inside `except` handlers after line 916. Raises outside handlers carry no context (probe: `__cause__ is None` and `__context__ is None`).
- **F06 (X-1):**
  - The preset `disclaimer_vi` uses "Ncm và ISQ" and "không suy luận cơ học từ ảnh", and contains no `/` and no banned token. The loader re-validates it with `validate_clean_identifier(ascii_only=False, max_len=1024)` (`:1107-1127`).
  - Injected `mật độ xương`, `850 HU`, `D1-D4`, `vỏ cortical`, `Ncm/ISQ`, `gray 400`, `Misch`, and `bone density` are all rejected with `DISCLAIMER_POLICY_REJECTED`.
  - The QGroupBox title, all 9 new `_build` strings (QLabel, QCheckBox, placeholder, button), both static UNKNOWN strings, the 3 protocol labels, every `_ALLOWED_REASONS` token, and every formatted status across a 56-combination grid (7 torque/ISQ pairs × parafunction × graft × FDI-confirmed) all pass `validate_clean_identifier` and contain no `/`.
- **X-2:** `platform_lps=tuple(float(x) for x in plat)` (`:1611`). `plat` comes from `_coerce_adapter_vec3`, which accepts tuples, lists, and 1-D (3,) numpy float arrays; the probe ran float32 and float64 ndarray poses successfully.

### 3. Clinical F06 isolation and UI lifecycle (201-1..201-5, Trim 5) — PASS
- **201-1:**
  - Torque and ISQ come only from `self.torque_edit` and `self.isq_edit` (`QLineEdit()` with only a placeholder, so they start empty), read through `_read_clinician_text`.
  - The adapter reads only `pose.platform_lps` (`:1572`).
  - The AST test (`test_…:1139-1179`) walks the 11 named new methods. It checks Name, Attribute, arg, and str constants for `volume`, `mask`, `voxel`, `labelmap`, `bundle`, and `bone`, and asserts that all 11 methods were found.
- **201-2:**
  - These inputs are never coerced to `None`; each raises `INPUT_INVALID`: `"abc"`, `"-5"`, `"0"`, `"-0"`, `"105"`(ISQ), `"0.5"`(ISQ), `"nan"`, `"inf"`, `"1e2"`, `"3,5.0"`, `"35 Ncm"`, `"--5"`, `"."`, `"1,000,0"`.
  - In the UI, each of them shows `UNKNOWN (INPUT_INVALID)` and sets `last_primary_stability_qc = None`.
  - `"38,5"` parses to 38.5.
  - `_select_measurement_source` (`:1525-1533`): no grid case produced `CONTRADICTS_MEASUREMENT_SOURCE`.
  - `(None, None)` with no flags gives `UNKNOWN` + `INCOMPLETE_PRIMARY_STABILITY_DATA`; with parafunction or graft checked it gives `FAIL` (verified over the whole grid).
- **201-3:**
  - All 12 new attributes have class-level `None` defaults (`implant_edit.py:52-63`).
  - `_stability_pose_key` uses `getattr` throughout and a try/except `_safe_vec_key`. With `current_pose=object()` and a bare `SimpleNamespace()` session, nothing raises (probe `v2_28_style_no_raise`).
  - `refresh()` calls `_sync_primary_stability_ui(editor)` (`:704`) **before** the `editor is None` early return (`:705-715`). That clears the QC and disables the box behind `box is not None`.
  - The box is a pure `qt.QGroupBox` with no `ctk` and is not added to `_edit_widgets`. `test_real_implant_scene.py` passes.
  - `_clear_autoplan` is untouched.
- **201-4:** `_primary_stability_allowed` (`:480-487`). The probe shows:

  | Condition | Box enabled |
  |---|---|
  | clinician, not preview | True |
  | clinician + `preview_only=True` | False |
  | patient mode | False |
  | mode `None` | False |
  | `editor None` | False |

  `_on_evaluate_primary_stability` re-checks the gate and fails closed to `QC_UNAVAILABLE`.
- **201-5 / Trim 5:**
  - `loading_mode` always comes from the preset, which is pinned to `"single_unsplinted"` (`:1316`, `:1621`). The formatter rejects any other mode (`:1672`). There is no splinted UI.
  - Evaluation runs synchronously, with no executor or future.
  - `_live_review_graph` returns `rg if type(rg) is _REVIEW_GRAPH_CLS else None` (`:489-494`). `session.gate.graph` is the real attribute used across the UI.
  - A spoofed `ReviewGraph` subclass is dropped (`review_graph_attached=False`) and its snapshot is unchanged. A real `ReviewGraph` is attached and the `(rg.a, rg.log)` deepcopy is unchanged.
  - Stale QC is cleared on: pose change (platform, axis, diameter, length, editor id), FDI change, switch to preview-only, input edit (`textChanged`/`toggled`), `_drop_editor()` (`:360-363`), `dispose()` (through `_drop_editor`), and `_on_editor_change` (`:670-673`).
- **Extra fail-closed checks:**
  - FDI `99` → `QC_UNAVAILABLE`.
  - `real_fdi_confirmed=True` (bool) is treated as unconfirmed because of the `type is int` check.
  - Pose `object()` with an allowed editor → `QC_UNAVAILABLE`.

---

## Adversarial verification log

**Environment:** shared `.venv` at `../../implantvn/.venv` (Python 3.14.6). `import ivn` → `…/AUDIT-WAVE25-201/ivn/__init__.py`, i.e. the correct worktree. Env: `LANG/LC_ALL=en_US.UTF-8 PYTHONUTF8=1`.

1. **Targeted pytest, bundle unmounted:** `2 failed, 274 passed, 2 skipped`.
   - The 2 failures are `test_real_implant_scene` raising `RealSampleError` because `IVN_EXTERNAL_SAMPLES_DIR` is not configured. This is environmental, not a code fault.
   - The 2 skips are the #201 real-bundle cases (see F-2).
2. **Targeted pytest with `IVN_EXTERNAL_SAMPLES_DIR=/Users/dinhphuhuy/Desktop/implant/external_sample_data/blueskybio/cases`:** **`278 passed, 3 warnings in 116.64s`**. Files run:
   - `tests/test_v2_201_wire_primary_stability_loading_qc.py`
   - `tests/test_v2_155_primary_stability_and_immediate_loading_qc.py`
   - `slicer/ImplantVN/tests/test_v2_28_implant_edit_new_guard.py`
   - `slicer/ImplantVN/tests/test_real_implant_scene.py`

   The warnings are pre-existing degenerate-face mesh notices. `real_lower` (FDI 46) and `real_upper` (FDI 16) run the adapter preop→`UNKNOWN INCOMPLETE…` and intraop 40 Ncm / ISQ 74 → `PASS IMMEDIATE_LOADING_CANDIDATE`, and the `ReviewGraph` is not mutated.
3. **Inline adversarial probe** (`scratch/probe201.py`, outside the repo): **84/85 PASS**. Coverage:
   - Trim 1 byte-identity, parents[4], key-set and type tampering
   - NaN constant, duplicate key, 70 KB oversize
   - Symlink leaf, symlink parent dir, bytes paths, dir, FIFO, missing-file zero echo
   - 8 banned disclaimer strings, 14 invalid clinician strings, 5 valid parses
   - The 56-case verdict/F06 grid, numpy float32 vectors
   - Real vs spoofed `ReviewGraph`
   - Mode/preview gating, every stale-clear trigger, bare instance and v2_28-style objects
   - Invalid or bool FDI, F06 sweep of the new UI strings

   The single miss, `bare_dispose_safe`, is pre-existing (F-3).
4. **AST sweep:** 0 `raise` statements in `except` blocks (lines >916) without `from None`.

## Pass/fail reasoning

There are no P0 or P1 findings:
- The F06 boundary holds: only clinician-entered mechanical values reach the measurement, and no emitted string carries a banned token or `/`.
- Invalid non-empty input never collapses to "unmeasured".
- The decision path fails closed to `UNKNOWN`/`QC_UNAVAILABLE`.
- The `ReviewGraph` is read-only and spoof-rejected.
- The UI lifecycle is safe on bare and partial objects.
- Diff hygiene and Trim 1 are exact.

The remaining items are optional hardening (F-1), a pre-merge process requirement for the Lead (F-2: PythonSlicer `REAL_CASES` evidence and the gate record), and pre-existing behaviour (F-3).

**Evidence level:** synthetic plus the 2 real sample bundles under `.venv` pytest (adapter level). This is **not** a PythonSlicer UI run, and **not** clinically validated.
