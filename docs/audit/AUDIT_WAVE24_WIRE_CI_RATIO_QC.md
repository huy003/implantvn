# AUDIT — Wave 24 Slice B (#197 WIRE-CROWN-IMPLANT-RATIO-QC)

- Target Commit SHA: 378cff3c39d0c31f3af51c75ff51fe2dbb05a30a
- Base Main SHA: 6a567d0a
- Auditor: Claude Opus 5.5 High (max5x)
- Implementer: Gemini 4 Neon High (`gultra3`), so this audit comes from a different vendor and a different session.
- Date: 2026-12-19
- VERDICT: PASS
- Findings Summary: P0=0, P1=0, P2=0, P3=5

## Scope check

`git diff --stat main..HEAD` shows exactly 4 files and 1672 added lines minus 13 removed:
`config/presets/crown_implant_ratio_qc_ivn.json` (new), `logic/crown_implant_ratio_step.py`, `ui/prosthetic_panel.py`, and `tests/test_v2_197_wire_crown_implant_ratio_qc.py` (new). Nothing under `tests/contracts/` changed. The worktree was clean after the audit. Probes ran from `/tmp/w24b_probe` with `python -I`, and that directory was deleted afterwards.

## Test runs (this auditor)

- Command: `.venv` `pytest -q -o addopts="" tests/test_v2_197_… tests/test_v2_142_…`
- Result: **46 passed, 2 skipped, 2 failed in 19.43s**.
- The 2 failures are `test_v2_142::test_real_clinical_bundle_smoke…[real_lower|real_upper]`, which raise `RealSampleError: Chưa có bundle ca thật …`.
  - Cause: this audit worktree has no `outputs/demo_bundles/` and no `config/external_samples.local.json`. Both are gitignored, so the missing data is an environment gap and not a code defect.
  - That test is unchanged by this diff.
  - I did not copy the bundles in, because that would have left files in the worktree.
- Real-bundle evidence (B-12) therefore rests on the Lead's pre-audit PythonSlicer run (`real_lower` FDI-46, `real_upper` FDI-16; h=8 mm gives PASS with C-I 0.798, h=16 mm gives FAIL). I accept that run as recorded but did **not** reproduce it.

## Checklist results

### 1. B-4, B-5, B-6: preset schema, source, and loader — PASS

- **Default preset path.** `DEFAULT_…PRESET = Path(__file__).resolve().parents[4]/config/presets/…`. `is_file()` is True, and the path resolves to `config/presets/crown_implant_ratio_qc_ivn.json` under the repo root.
- **Preset source.** `preset_source` is `ivn_estimated_no_bsr_formula`. A tampered `"bsr_observed"` is rejected with `INVALID_PRESET_SOURCE`.
- **Assumptions block.** There is a separate top-level `assumptions` block, `{crestal_bone_loss_mm: 0.0, occlusal_load_direction: "implant_axis"}`, with an exact key set.
  - The `parameters` key set must equal `_THRESHOLDS_FIELDS`. Each of these is rejected with `INVALID_PARAMETERS_SECTION`: an extra key, a missing key, and `crestal_bone_loss_mm` moved into `parameters`.
  - Bone loss ≥ `min_anch` is rejected with `BONE_LOSS_EXCEEDS_MIN_ANCHORAGE`.
- **`preset_path` type checks.**
  - `""` and `"   "` are rejected with `EMPTY_PRESET_PATH`.
  - `True`, `0`, `1.0`, `b"x"` and `["a"]` are rejected with `INVALID_PRESET_PATH`.
  - `PurePath` is accepted, which is correct because it is `os.PathLike`.
- **Symlink checks.**
  - A symlinked leaf, a symlinked parent directory, and `lnd/../good.json` (where `lnd` is a symlink) are all rejected with `SYMLINK_PATH_REJECTED`.
  - The anchor itself is never `lstat`ed.
  - The macOS `/tmp`, `/var` and `/etc` aliases are exempt; I used a real path under `/tmp/…` to exercise this.
  - On Windows, the junction fallback uses `st_reparse_tag` values 0xA0000003 and 0xA000000C.
- **File checks.**
  - A directory and `/dev/null` are rejected with `NOT_REGULAR_FILE`.
  - A file over 65536 bytes is rejected with `PRESET_FILE_TOO_LARGE`.
  - Bad UTF-8 is rejected with `INVALID_UTF8`.
  - A missing file is rejected with `UNREADABLE_PRESET_FILE`.
  - The file is opened with `O_NOFOLLOW`, followed by an `fstat` regular-file check and a bounded read loop.
- **JSON content checks.**
  - `NaN` and `Infinity` are rejected with `NON_FINITE_JSON_CONSTANT`.
  - `1e999` is rejected with `NON_FINITE_PARAMETER`.
  - Duplicate keys are rejected with `DUPLICATE_JSON_KEY`.
  - A boolean parameter is rejected with `INVALID_NUMERIC_PARAMETER`.
  - `-0.0`, in either a parameter or the bone-loss assumption, is rejected with `NEGATIVE_ZERO_REJECTED`.
  - Schema version `True` is rejected with `UNSUPPORTED_SCHEMA_VERSION`.
  - `requires_doctor_confirmation: 1` is rejected with `CONFIRMATION_MUST_BE_TRUE`.
- **Disclaimer content.** Appending `/`, a fake patient name plus phone number, or a `C:\Users` path to the disclaimer is rejected with `DISCLAIMER_POLICY_REJECTED`.
- **Zero-echo errors.** All 40 adversarial cases raised a static message with `__cause__ is None` and no text from the input.

### 2. B-7: clinical honesty and no forward slashes — PASS

- **`disclaimer_vi` disclosures.** It discloses `0.0 mm` crestal bone loss, axial `0 độ` load on the illustrative opposing mesh, and the exact phrase "chưa tính chiều cao trụ phục hình (abutment) và mô mềm". It contains no `/`.
- **Status line 3.** Rendered text: "Giả định chưa đo: tiêu xương mào 0.0 mm (ngang platform), lực nhai dọc trục (0.0 độ) trên mặt đối khớp minh họa, chưa tính chiều cao trụ phục hình (abutment) và mô mềm — cần bác sĩ xác nhận."
- **Slash check.** The PASS, FAIL and UNKNOWN status strings contain no `/`.
- **Identifier validation.** Every line passes `validate_clean_identifier(ascii_only=False, max_len=1024, allow_iso_utc=False, allow_dicom_geometry_keys=False)`.
  - The validation is per line because the 3-line block is joined with `\n`, and the guard correctly rejects `\n` as `FORBIDDEN_UNICODE_CATEGORY`.
  - The test file also validates per line (lines 470, 499 and 531), and `ci_ratio_label` is a word-wrapped QLabel, so per-line is the correct contract.
- **Tampered bundles.** A tampered `disclaimer_vi` (containing `x/y`) or an out-of-set failure reason makes the formatter return the static `UNKNOWN (QC_UNAVAILABLE)` line.

### 3. B-1, B-2, B-8, T-6: adapter geometry and signs — PASS (independent analytic probe)

- **Synthetic probe setup.** A crown box of height h sits on the platform, the implant length is L=10, the diameter is D=4, and `axis_lps` is scaled ×3 so it is not a unit vector.
- **h=8.** Anatomical C-I = 0.8000 (h/L), clinical C-I = 0.8000, α = 0.0°, eccentricity = 0, and anchorage = 10.00 mm. Status is PASS. A ReviewGraph passed in compares byte-identical (pickle) after the call.
- **h=16 with `fdi_confirmed=False`.** C-I = 1.60. Status is FAIL with `ANATOMICAL_CI_RATIO_EXCEEDED` and `CLINICAL_CI_RATIO_EXCEEDED`. The status line includes "· FDI chưa xác nhận".
- **Force tilted 30° from the axis.** α = 30.000°, giving `OFF_AXIS_LOAD_ANGLE_EXCEEDED`, and `assumed_axial_load` is False.
- **Contact point offset 3 mm laterally.** Eccentricity = 3.000 mm, giving `OCCLUSAL_ECCENTRICITY_EXCEEDED` and `ECCENTRICITY_TO_DIAMETER_EXCEEDED`.
- **Tilted axis (0.3, −0.2, −0.9) with a translated platform.** C-I = 0.8000 and α = 0.0, so the result is invariant under rigid transforms.
- **Signs, read in the code:**
  - `axis_apical_to_coronal_lps = -axis_unit`
  - default force = `+axis_unit`
  - radius = `0.5·diameter_mm`
  - bone loss comes only from `preset.assumptions`
  - Passing a `crestal_bone_loss_mm=` keyword raises `TypeError` because the keyword does not exist, as T-6 requires.
- **Pose handling.** The pose is duck-typed through `getattr`, with no `EditPose` type check.
- **Rejected inputs.**
  - A zero axis, a 1e-13 axis, and a zero force direction are rejected with `ZERO_OR_NONFINITE_DIRECTION`.
  - A NaN axis component is rejected with `NON_FINITE_NUMBER`.
  - These numeric values are rejected with `INVALID_NUMERIC_TYPE`: diameter `True`, diameter `np.bool_`, a diameter that is a `float` subclass, and length `"10"`.
  - Infinite diameter and NaN length are rejected with `NON_FINITE_NUMBER`.
  - Diameter `0` is rejected with `OUT_OF_RANGE`.
  - A boolean platform array, a 4-element platform, and a missing platform are rejected with `INVALID_VEC3`.
- **Accepted numeric type.** `np.float32` is accepted, as intended.
- **FDI checks.**
  - `site_fdi` values `True`, `np.int64(46)`, `19`, `51` and `46.0` are rejected with `INVALID_PERMANENT_FDI`.
  - `fdi_confirmed` values `1` and `None` are rejected with `INVALID_BOOL_FIELD`.
- **Spoofed ReviewGraph.** A fake class is rejected with `INVALID_REVIEW_GRAPH_TYPE`, inherited from the diagnostics layer.

### 4. B-3, B-9, B-10: ProstheticPanel wiring, isolation and lifecycle — PASS

These points are from a line-by-line read of the diff plus `test_v2_197` lines 615–756.

- **Site and FDI confirmation (B-1).** `_on_collision` passes the real `site`. `fdi_confirmed = getattr(session, "real_fdi_confirmed", None) is not None`.
- **ReviewGraph check (B-3).** `type(rg) is _REVIEW_GRAPH_CLS`, imported from `ivn.review`. The tests confirm that a subclass and a class renamed to `__name__ = "ReviewGraph"` both end up with `review_graph_attached=False`.
- **Ordering.** `_publish_draft("CrownContact")`, `last_collision` and the `collision_label` text are all set **before** the C-I QC runs, which is wrapped in `try/except Exception`.
- **Failure path.**
  - On failure, the panel sets `ci_ratio_qc_error = "QC_UNAVAILABLE"` and shows the static UNKNOWN text.
  - `CrownContact` and `last_collision` are kept, as tested with a corrupt-preset canary.
  - The canary file name and body never reach the labels.
- **MRML attributes.** `SetAttribute` has its own `try/except`, as tested with a raising node.
- **Banner styles.** PASS uses `_WARN_STYLE`; FAIL and UNKNOWN use `_ERR_STYLE`. `_OK_STYLE` is never used on this path.
- **Clearing state.** `_drop_crown` clears all 3 pieces of C-I state plus `ci_ratio_label`, with guards for `None`. `dispose()` calls `_drop_crown`.
  - `refresh()` triggers clearing on a pose change, an FDI change, or an IOS change through `_input_key` (which includes `real_fdi_confirmed`).
  - It also clears when leaving Step 6 now that the C-I state is included in the leaving-step condition. All 6 triggers are tested.
- **Bare instance.** The class-level defaults make a bare `object.__new__` instance safe.

### 5. B-11: AST and monkeypatch rules; Python 3.9 — PASS

- `crown_implant_ratio_step.py` contains no `import re` and no `"re.compile"` substring anywhere. The only matches for `qt`, `vtk` and `re` are the docstring prose on line 6 and the identifier `qtype`, neither of which is an import.
- It has no slicer, vtk, qt or PyQt/PySide imports and no relative imports.
- New `ivn` and `json` callables are bound at module load: `_evaluate_crown_implant_ratio_qc`, `_CrownImplantRatioError`, `_JSON_LOADS` and `_JSON_DUMPS`.
- `ast.parse(feature_version=(3,9))` passes on all 3 Python files.
- The standalone `spec_from_file_location` load and the monkeypatch checks are covered by `test_ast_hygiene_…`, which passed.

## Findings

No P0, P1 or P2 findings.

| ID | Sev | Location | Finding |
|---|---|---|---|
| F-1 | P3 | `crown_implant_ratio_step.py` `_read_regular_preset_text` | Time-of-check vs time-of-use (TOCTOU) gap. The pre-open `lstat`/`resolve` result is not compared with the post-open `fstat` (`st_dev`/`st_ino`). `O_NOFOLLOW` protects only the leaf, so swapping a parent directory between the chain check and `os.open` is theoretically possible. Risk is low: the path is a programmatic keyword pointing at a local config, and the default is `parents[4]`. |
| F-2 | P3 | `load_crown_implant_ratio_qc_preset` | A `PathLike` whose `__fspath__` returns `bytes` is rejected correctly, but with the misleading code `EMPTY_PRESET_PATH`; `INVALID_PRESET_PATH` would be accurate. Fail-closed is unaffected. |
| F-3 | P3 | `_ALLOWED_PRESET_SOURCES` | Also accepts the undocumented alias `"ivn_estimated"`. It is still honest and still not `bsr_observed`, but it goes beyond B-5. Consider restricting it to `ivn_estimated_no_bsr_formula` only. |
| F-4 | P3 | `format_crown_implant_ratio_qc_status` line 3, and `disclaimer_vi` | The text "(ngang platform)" is hardcoded, and the disclaimer's "tiêu xương mào 0.0 mm" is static, while the loader accepts any `0 ≤ bone_loss < min_anch`. If the preset is later edited to a non-zero value, status line 3 would read "1.5 mm (ngang platform)" and the disclaimer would still say 0.0, which is an honesty mismatch. The shipped preset is 0.0, so this cannot happen today. Either tie the wording to the value or pin bone loss to exactly 0.0 in the loader. |
| F-5 | P3 | `prosthetic_panel.py` `_on_collision` | `fdi_confirmed` uses `is not None`, but `site` uses truthiness (`raw or demo`). A falsy, non-`None` `real_fdi_confirmed` (for example `0`) would substitute the demo FDI while reporting it as confirmed. This is unreachable today, because `session_panel.py:60` only assigns a validated `state.site_fdi`. Separately, `_drop_crown` on a bare instance still needs `_draft_nodes` and `_print_timer`, which predate this change and have no class defaults. |

## Verdict

**PASS (P0=0, P1=0, P2=0, P3=5).** I found no blocking issue for B-1 through B-12, T-6 or T-7. The P3 items are optional follow-up hardening.

One caveat for the Lead's records: the PythonSlicer run on the real bundles (B-12) is the Lead's own measurement, and this auditor did not re-run it, because the bundle data is missing from the audit worktree.
