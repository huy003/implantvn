# AUDIT — Wave 27 Slice 6: #219 ADAPTER-CPR-DISTORTION-QC

- **Audited SHA:** `7cbba2e0` (branch `team/WAVE27-ADAPTER-CPR`, audit worktree `AUDIT-WAVE27-219`)
- **Base `main` SHA:** `8750cd4e` (ancestor of HEAD: verified; the range has 1 commit)
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent; different vendor and session)
- **Date:** 2026-12-19
- **Reference:** Opus Step 2 review `wave27_c2_opus_review.md` (X-A..X-D, 219-1..219-6, T-1, T-4)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 5**

---

## 1. Findings

| ID | Sev | Location | Finding |
|---|---|---|---|
| F-1 | P3 | `slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:2073-2106` | The new `_a219_*` helpers are plain module globals, and the base `_assert_not_monkeypatched` integrity set does not cover them. Probe: after `m._a219_compute_adapter_reasons = lambda **k: ()`, an unverified affine-axis call returns `status="PASS"`. The formatter calls the same global, so it agrees and prints line 1 `… CPR: PASS`. 219-2 is met for the four named upstream bindings. Rebinding `cpr_distortion_diagnostics`, `_inspect_review_graph_readonly` or `_assert_not_monkeypatched` gives `MONKEYPATCH_DETECTED`, and rebinding `evaluate_cpr_distortion_qc` has no effect because the pinned `_ORIG_EVALUATE_QC` is used. An attacker with in-process write access could patch `format_*` directly anyway, so this is defense-in-depth only. #214 and #217 merged with the same pattern. Optional hardening: pin `_a219_ORIG_*` aliases, or add the two verdict helpers to an identity check at adapter entry. |
| F-2 | P3 | `cpr_distortion_step.py:2058-2068` | The sign normalization only flips when `r2[2] < 0`. Take a sagittal or coronal stack where the k-axis is horizontal (probe: k=(1,0,0)). The derived "superior" axis is then horizontal, `dot(axis,(0,0,1)) = 0`, and the upstream engine returns a spurious **FAIL** on a perfectly smooth arch: `ARCH_CURVE_SELF_INTERSECTS, CAUSTIC_SLICE_FOLDOVER_RISK, ARCH_KINK_ANGLE_EXCEEDED, ARCH_OUT_OF_PLANE_WAVINESS_EXCEEDED, SEGMENT_SAMPLING_NONUNIFORM`. This errs on the conservative side (FAIL, never a forged PASS). `CPR_SUPERIOR_AXIS_FROM_VOLUME_AXIS` is appended to `Lý do` and line 3 says the axis is "suy từ trục k … chưa xác nhận". Still, the geometric reasons are artifacts of the wrong axis. Recommendation: fail closed (error or `UNKNOWN`) when the absolute S-component of the derived axis is below about 0.5, with a labelled guard instead of a clinical threshold. Dental CBCT is almost always acquired axially, so impact is low. |
| F-3 | P3 | `cpr_distortion_step.py:2455-2466` | The formatter accepts any `collections.abc.Mapping` and calls `bundle.get(...)` outside a guard. A hostile `Mapping` whose `get` raises `RuntimeError` propagates instead of returning the static `UNKNOWN (QC_UNAVAILABLE)` line (probe confirmed). The adapter only ever emits a plain `dict`, so this is theoretical. It is the same class of issue as #217 F-2. Optionally require `type(bundle) is dict`. |
| F-4 | P3 | `tests/test_v2_219_adapter_cpr_distortion_qc.py:722-801` | Verification level of `test_07`: it uses the real `real_lower` and `real_upper` bundles only for `volume_affine_lps` and the platform-height anchor. The arch is a **synthetic** 22 mm circular arc, and the test runs under `.venv` pytest, not `PythonSlicer`. Record it as "real CBCT affine + synthetic arch, pytest". Do not record it as a PythonSlicer, real-arch or clinical validation (CLAUDE.md, Merge section). |
| F-5 | P3 | process / `config/presets/cpr_distortion_qc_ivn.json:4` | (a) `python scripts/check_wp_gate.py --wp 219` → `FAIL: Missing DONE file outputs/agent_mailbox/to_claude/219_DONE.md`. Only `AUDIT-V219_DONE.md` exists. This is a mailbox naming and convention item for the Lead to settle at merge time, not a code defect. (b) All 7 thresholds and the 8.0 mm slab / 1.0 mm thickness assumptions are `ivn_estimated_no_bsr_formula`. They carry the labels `ESTIMATED`, `draft_ai`, `requires_doctor_confirmation` and `RESEARCH ONLY`, so the merge is not blocked, but the BSR/OSS exhaustion item for CPR distortion thresholds should stay `OPEN`. |

No P0, P1 or P2 defects were found.

---

## 2. Scope and diff hygiene

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `7cbba2e0` ✅ |
| `git diff --stat 8750cd4e..HEAD` | Exactly 3 files: `config/presets/cpr_distortion_qc_ivn.json` (+24), `cpr_distortion_step.py` (+1387), `tests/test_v2_219_adapter_cpr_distortion_qc.py` (+801) ✅ |
| Lines 1–1342 of the step file vs. base | `diff` against `git show 8750cd4e:…` is byte-identical ✅. The test also pins SHA-256 `91eb6c8c…` |
| `tests/contracts/`, `ivn/cpr_distortion_qc.py` | 0 changes ✅ |
| Top-level rebinding (independent AST scan of the appended block against base) | `rebound: []`. The only non-def/assign statement is `__all__.extend([...])`. New public names are exactly the 5 exported symbols, and every other new name is `_a219_`-prefixed ✅ |
| Imports | Only `os`, `stat` and `pathlib.Path`, all aliased (`_a219_os_mod`, `_a219_stat_mod`, `_a219_Path`), plus `Mapping` and `FrozenInstanceError` aliased. Zero `re`, `numpy` or `subprocess` imports. `json` and `math` are reused, not re-imported ✅ |
| Py3.9 AST | `ast.parse(..., feature_version=(3,9))` is clean ✅ |
| 219-6 banned substrings | Case-insensitive `orthovn`/`bracket`/`cephalo` in the step file: **0** ✅. The string `dạng ảnh` is absent ✅ |
| Test file | No `subprocess`, `git` or `os.system` ✅ |

## 3. Opus Step 2 override verification

| Item | Evidence | Status |
|---|---|---|
| **X-A** | Line 1 is frozen at `:2663-2666` as `QC biến dạng độ cong và độ xiên lát cắt CPR: {badge} · ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận`, and the fallback is identical in shape. Probe: a real upstream-FAIL bundle (`CAUSTIC_SLICE_FOLDOVER_RISK`, `SLICE_OBLIQUITY_EXCEEDED`, `RIDGE_WIDTH_EXAGGERATION_EXCEEDED`) gives **3 lines**, with line 1 `… CPR: FAIL · …`, not the fallback. This holds for both the unverified and the fully verified FAIL. | ✅ |
| **X-B** | Plain `__slots__` class, no decorator (AST shows no `@dataclass`). `__init_subclass__` raises `TypeError` (`:1472`), plus a `type(self)` check in `__init__`. `__setattr__`/`__delattr__` raise `FrozenInstanceError`. Tuple `__eq__`/`__hash__`. Probe: mutation raises `AttributeError`, and subclassing raises `TypeError`. | ✅ |
| **X-C** | The loader has a lexical and anchored symlink/junction chain walk, `lstat` → `resolve(strict)` with an `(st_dev, st_ino)` match (`:1687`) → `open(O_NOFOLLOW)` (`:1693`) → `fstat` with an `(st_dev, st_ino)` match (`:1704`). Size is capped at `<= 65536` three times (lstat, fstat, bounded read loop). Duplicate keys and NaN/Inf JSON constants are rejected. `disclaimer_vi` is checked at load time with `validate_clean_identifier` (`:1810`). The loader does not call the integrity assert: a probe rebound `_ORIG_STEP_ASSERT_NOT_MONKEYPATCHED` to a raising stub and the loader still succeeded. | ✅ |
| **X-D** | The formatter recomputes `expected_adapter_reasons` from the bundle flags and re-derives the verdict (`:2600-2620`). Probes "clear reasons, keep flags" and "flip `arch_curve_verified=True` while keeping `superior_axis_from_volume`" both give `UNKNOWN (QC_UNAVAILABLE)`. | ✅ |
| **219-1** | Unregistered `spec_from_file_location` load: module exec, preset load, equality and hash, immutability and subclass rejection all succeed. `evaluate_chairside_cpr_distortion_qc(...)` raises the module's own `CprDistortionStepError("module: INTEGRITY_CHECK_FAILED")`, not `AttributeError` or `TypeError`. | ✅ |
| **219-2** | `_ORIG_STEP_ASSERT_NOT_MONKEYPATCHED()` `:2204`, `_ORIG_INSPECT_REVIEW_GRAPH` `:2212`, `_ORIG_EVALUATE_QC` `:2389`, `_ORIG_CPR_DISTORTION_DIAGNOSTICS` `:2398`. Rebind probes: `cpr_distortion_diagnostics`, `_inspect_review_graph_readonly` and `_assert_not_monkeypatched` give `MONKEYPATCH_DETECTED`. A raising stub for `evaluate_cpr_distortion_qc` is ignored (pinned binding used). See F-1 for the new `_a219_*` helpers. | ✅ |
| **219-3** | An axis derived from the affine always adds `CPR_SUPERIOR_AXIS_FROM_VOLUME_AXIS` (`:2325`). With `arch_curve_verified=True` plus affine only, the call raises `EXPLICIT_SUPERIOR_AXIS_REQUIRED_WHEN_VERIFIED` (`:2322`). A full `CprArchCurveSpec` or dict carries its own axis and is allowed. Sign-normalization probes: `diag(.3,-.3,-.3,1)` gives `(0,0,1)`, and a 20° tilted, flipped-k affine gives `(0,-0.342,0.940)` with S>0. The edge case S=0 is covered by F-2. | ✅ |
| **219-4** | The honest-FAIL fixtures (`test_04`, `test_07`) assert `CAUSTIC_SLICE_FOLDOVER_RISK`, and the probe reproduces it from real upstream code. | ✅ |
| **219-5** | `.tolist()` duck-typing on `type.__module__=="numpy"`, with bool/non-numeric dtypes rejected. `_MAX_CONTROL_POINTS=1024`. Probes: an M=1024 ndarray is accepted; M=1025 as an ndarray or a list gives `INVALID_CONTROL_POINT_COUNT`; a bool `(5,3)` array gives `INVALID_CONTROL_POINTS`. | ✅ |
| **219-6** | 0 hits (see §2). | ✅ |
| **T-1 / T-4** | `test_01` uses a single AST subset + no-dupes check (159 old names ⊆ new names), not a verbatim list. The test suite is consolidated into 7 tests. | ✅ |

## 4. Adversarial verification log

Environment: `.venv/bin/pytest -o addopts=""`, `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"`, with `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` set to `implantvn/outputs/demo_bundles`. Probe scripts ran outside the repo (`/tmp/probe219/`).

- `tests/test_v2_219_adapter_cpr_distortion_qc.py` + `tests/test_v2_157*.py`: **30 passed** in 33 s, with 0 skips, so the `real_lower` and `real_upper` bundles were mounted.
- `tests/contracts/`: **382 passed**, 4 warnings, in 247 s.
- **F06 sweep:** 38 evaluated bundles: {arch verified ×, site verified ×, sites none/orthogonal/oblique ×, affine vs explicit axis ×, slab given/assumed} plus 6 `CprArchCurveSpec` combinations plus a straight line (min_r `None`) and a 90° site. All gave **3-line output with 0 fallbacks**, so no F06 or person-name false positive hides a verdict.
- **Formatter tampers:** each of the following gives the static `UNKNOWN (QC_UNAVAILABLE)`: status forced to PASS on upstream FAIL, `upstream_status` FAIL→PASS, an `np.float64` slab width, upstream reasons dropped from diagnostics, and `evidence_tier="VERIFIED"`. A hostile `Mapping` raises (F-3).
- **Loader:** each of these is rejected with a static, zero-echo code:
  - symlinked file → `SYMLINK_PATH_REJECTED`
  - symlinked parent directory → `SYMLINK_PATH_REJECTED`
  - 70 KB file → `PRESET_FILE_TOO_LARGE`
  - `bytes` path → `INVALID_PRESET_PATH`
  - `bytes`-returning PathLike → `INVALID_PRESET_PATH`
  - directory or FIFO → `NOT_REGULAR_FILE`
  - missing file whose path contains a PHI-like name → `UNREADABLE_PRESET_FILE` (no echo)
  - PHI in the disclaimer → `DISCLAIMER_POLICY_REJECTED`
  - bool parameter → `INVALID_NUMERIC_PARAMETER`
  - `NaN` → `NON_FINITE_JSON_CONSTANT`
  - duplicate key → `DUPLICATE_JSON_KEY`
- **ReviewGraph:** `__dict__` is unchanged after evaluate. A non-`ReviewGraph` value raises `INVALID_REVIEW_GRAPH_TYPE`.
- **Rule-5 precedence:** upstream FAIL is always preserved as FAIL, including when every flag is attested. Upstream PASS with any adapter reason becomes `UNKNOWN (<first reason>)`. PASS requires explicit axis + explicit slab + verified sites + `arch_curve_verified`; probe and `test_04` confirm this for all 4 input kinds.

## 5. Reasoning

All 6 must-fix items (X-A..X-D) and all 219-1..219-6 overrides are implemented and independently confirmed by probes. The append-only invariant holds byte-for-byte, and no pre-existing global is rebound. There is no new import of `numpy`, `re` or `subprocess`. Every forged-PASS vector reachable through the public API or by tampering with the bundle fails closed. The remaining items are defense-in-depth (F-1, F-3), a conservative false-FAIL on non-axial stacks (F-2), and verification-level or process notes (F-4, F-5). None of them can produce a false PASS through supported inputs, so **VERDICT: PASS (0/0/0/5)**.
