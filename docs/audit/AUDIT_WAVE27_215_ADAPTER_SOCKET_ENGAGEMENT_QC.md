# AUDIT — Wave 27 Slice 2 · #215 ADAPTER-SOCKET-ENGAGEMENT-QC (V2-111 chairside adapter)

- **Audited SHA:** `aeb0cb96` (`team/WAVE27-ADAPTER-SOCKET`, commit `feat(slicer): V2-215 add hardened chairside socket engagement QC adapter (#111)`)
- **Base `main` SHA:** `b60a7e90` (it is an ancestor of HEAD; the diff is one commit)
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent, cross-ecosystem, Step 5)
- **Date:** 2026-12-19
- **Mode:** Read-only. This report is the only file written. Nothing was committed and no code or tests were edited.

## VERDICT: PASS

**Severity tally: `P0: 0 | P1: 0 | P2: 0 | P3: 3`**

None of the findings block the merge. Every Opus Step 2 override in scope (`X-1..X-4`, `215-1..215-3`, `T-2`) was verified through code reading and an independent runtime probe. That includes the real 136 M-voxel `real_lower` and the `real_upper` run under both the venv (Py 3.14) and **PythonSlicer 3.9.10** (UTF-8).

---

## 1. Findings

| ID | Sev | Location | Finding | Why it does not block |
|---|---|---|---|---|
| F-1 | P3 | `tests/test_v2_215_adapter_socket_engagement_qc.py:37` and `:1084-1091` | The `pytest.skip("pydicom not installed…")` branch in the real-case test can never run. The module-level `from ImplantVNLib.logic.implant_edit import EditPose` imports the package `ImplantVNLib/logic/__init__.py`, which pulls in `layers.py`, then `ivn/geom/dicom_io.py`, then `pydicom`. So without pydicom the whole file errors at collection instead of skipping. I reproduced this with a meta-path finder that blocks pydicom. | `test_v2_111` and `test_v2_200..209` already use the same import pattern. The production module loads standalone without pydicom (verified), and `test_wave20_geom_p1` passes with pydicom blocked (13/13). Optional cleanup: load `EditPose`/the step through `spec_from_file_location`, or drop the dead branch. |
| F-2 | P3 | `slicer/ImplantVN/ImplantVNLib/logic/socket_engagement_step.py:1487-1494` (`_a215_coerce_float`) | The numpy scalar allow-list is keyed on `type.__module__.startswith("numpy")` plus the class `__name__`. A hand-crafted class with `__module__="numpy.x"` and `__name__="float64"` passes, and its `__float__` runs. | The result is re-checked: it must be a Python `float`, finite, and within `_UI_MAX_FINITE_MAGNITUDE`. Errors are static and nothing is echoed. An attacker would need code execution inside the caller. Hardening (`isinstance(value, np.generic)`) is optional. |
| F-3 | P3 | `socket_engagement_step.py:2348-2368` (formatter line 2) | When `socket_void_mask_zyx is None`, line 2 still prints `Độ bám chóp` (always) and `Bám khẩu cái` (whenever the buccal direction was supplied) as numbers. These are computed on `native_bone = bone` because no socket void was subtracted. | Status can never be PASS in this case (the adapter reason is `SOCKET_VOID_MASK_UNSEGMENTED`). Line 3 says `Giả định: chưa phân vùng riêng hốc nhổ răng`. The gap is already shown as `chưa đo`. X-4 as written by Opus scoped only buccal-direction-assumed metrics, and that is fully met. Optional: add a `(chưa trừ hốc nhổ)` qualifier. |

Informational (not a finding): `import re` exists at `socket_engagement_step.py:11`. It is in the **byte-identical pre-existing prefix** (`git show b60a7e90:…` line 11 is the same), so this branch did not add it. The appended block (L708–2409) has no `re` import. The raw `"import re"` substring traps in `test_v2_147`/`test_v2_150` target other step files.

---

## 2. Checklist verification (code + runtime)

### 2.1 SHA and diff hygiene — PASS
- `git rev-parse --short HEAD` returns `aeb0cb96`, and the worktree is clean.
- `git diff --stat b60a7e90..HEAD` touches exactly 3 files:
  - `config/presets/socket_engagement_qc_ivn.json` (+24)
  - `slicer/.../socket_engagement_step.py` (+1702)
  - `tests/test_v2_215_adapter_socket_engagement_qc.py` (+1186)
- `git diff --check` is clean.
- `diff <(git show b60a7e90:…socket_engagement_step.py) <(head -707 …)` shows **no difference**: lines 1–707 are byte-identical, and the append starts at L708.
- `git diff --quiet b60a7e90..HEAD -- tests/contracts ivn/socket_engagement_qc.py` succeeds, so there are **zero edits** to the contracts or to the upstream module.
- AST check (`feature_version=(3,9)`) on both the step file and the test file parses cleanly.
  - There are **no duplicate top-level bindings**; `__all__` is the only rebound name, and it is exempt.
  - The appended block has **no decorators**, **no `dataclass`/`dataclasses` import**, and **no relative import**.
- A case-insensitive search for `cephvn` finds nothing in any of the 3 files.
- Unregistered standalone load works under both the venv and PythonSlicer 3.9.10:
  - `spec_from_file_location("a215_probe_unreg_mod", …)` followed by `exec_module` succeeds, and the name is absent from `sys.modules` both before and after.
  - It also succeeds with **pydicom blocked**.
- Preset object:
  - It is a plain `__slots__` class with no `__dict__`.
  - `setattr` and `delattr` raise a plain `AttributeError`.
  - A subclass raises `SUBCLASS_REJECTED`.
- The `test_wave20_geom_p1_metal_locator_socket_mesh.py` unregistered loader (L54-57) passes 13/13 with pydicom blocked by a meta-path finder.

### 2.2 T-2 — strict `_a215_validate_review_graph` — PASS
- L754-959 is a semantically line-for-line clone of `asc_emergence_step.py:42-193`.
  - I normalized the prefixes and diffed the two by eye. The logic, error codes and order are identical.
  - It imports via `from ivn import review as _a215_review` (L729), with no relative import and no `asc_emergence_step` import.
  - The only divergence is that `_a215_ARTIFACT_FIELDS` uses `Artifact.__dataclass_fields__.keys()` instead of `dataclasses.fields()`, which avoids importing `dataclasses`. I verified at runtime that the two sets are equal.
- Runtime probes:

| Input | Result |
|---|---|
| Genuine `ReviewGraph()` | Accepted |
| `ReviewGraph` subclass | `INVALID_GRAPH_OR_LOG_DESCRIPTOR` |
| Duck-typed `object()` | `INVALID_GRAPH_OR_LOG_DESCRIPTOR` |
| Injected extra `__dict__` field | `INVALID_FIELDS` |
| Corrupt `_graph_nonce` | `INVALID_STORAGE` |

- Validation runs **before** the preset load and before any evaluation (L1861-1862).

### 2.3 215-1 / 215-2 — axis, handedness, crop — PASS
- **The axis is not negated.**
  - L1886 normalizes `pose.axis_lps` as-is and passes it to both `SocketImplantSpec.axis_lps` (L2021) and the crop as `axis_platform_to_apex_lps`.
  - Runtime check on the phantom: axis `(0,0,+1)` gives apical = 4.75 mm and PASS. Axis `(0,0,-1)` gives apical = 1.00 mm and FAIL `APICAL_ENGAGEMENT_INSUFFICIENT…`. So the direction is honored as platform→apex.
- **Handedness and rigidity:**

| Input | Result |
|---|---|
| Left-handed affine | `LEFT_HANDED_AFFINE_REJECTED` |
| Left-handed explicit direction | `LEFT_HANDED_GRID_DIRECTION_REJECTED` |
| Sheared affine | `NON_RIGID_VOLUME_AFFINE` |

  - All three are static codes raised with `from None` (L1601-1607, L1647-1653). The `test_v2_111:1104` column-flip pattern was not copied.
- **R_reach:**
  - The adapter computes `max_implant_radius_mm = max(0.5·diameter, 0.5·collar_diameter)` (L1994-1997).
  - The crop sets `r_reach = max_rad + probe_max + 4·max(spacing)` (L1733), converts it per axis to index space (`r·inv_sp`), and takes the AABB of the segment endpoints `i0`, `i1`.
  - Bounds use `floor−1` and `ceil+2`, where the extra 1 accounts for the exclusive slice end, giving a ±1 guard. They are then clamped to the volume.
- I cross-checked against the upstream probe extents in `ivn/socket_engagement_qc.py`:
  - Upstream uses `r_max_outer = max(r_body, r_collar) + probe_max` (L1240).
  - The apex fenestration probe stays at `z ≤ L` and radius `≤ r_apex` (L1429-1444).
  - So every upstream sample lies inside the crop, and the `4·max(spacing)` term covers nearest-voxel rounding.
- **Empty ROI:**
  - A segment fully outside the volume raises `NO_BONE_IN_IMPLANT_ROI`.
  - A bone-free sub-volume raises the same code (L1753-1754, L1777-1778).
  - The ROI is never expanded back toward the full volume. The 1-voxel slab widening (L1756-1770) adds at most one voxel per axis.
  - With `format_socket_engagement_qc_status(None, error_code=…)` the result renders `UNKNOWN (QC_UNAVAILABLE)` and never PASS.
- **Crop parity (independent, harder than the shipped test):**
  - Setup: 4 random rigid rotations, anisotropic spacing (0.4/0.5/0.6 mm, permuted), origin `(10,-30,55)`, a noisy spherical bone blob with 3 % dropout, a void, an oblique axis, a random buccal direction, and a stepped collar. Each case was run both certified and uncertified (8 runs).
  - I compared the uncropped upstream `evaluate_immediate_socket_engagement_qc` against the adapter.
  - In all 8 runs, status, `failure_reasons` and `apex_fenestration` are equal, and **the max metric |Δ| is 2.13e-14 mm**, well under 1e-9. The ROI was strictly smaller than the volume every time.
- **Real cases (`bundle.masks` from `seg.npz`):**

| Run | Case | Mask | ROI | Result | Time |
|---|---|---|---|---|---|
| venv | `real_lower` | 450×550×550 = **136,125,000** voxels, bool, det = +1.0 | (141, 93, 93) | certified-no-void → FAIL with all 5 upstream reasons + 3 adapter reasons | **0.47 s** |
| venv | `real_upper` | 262×394×394 = 40.7 M voxels | (64, 57, 57) | FAIL | **0.12 s** |
| PythonSlicer 3.9.10, unregistered standalone module | `real_lower` | same | (141, 93, 93) | uncertified → `UNKNOWN (BONE_GEOMETRY_UNCERTIFIED)` | 1.38 s |
| PythonSlicer 3.9.10, unregistered standalone module | `real_upper` | same | (64, 57, 57) | `UNKNOWN (BONE_GEOMETRY_UNCERTIFIED)` | 0.33 s |

  - The `real_lower` ROI size matches the analytic value: 0.2 mm spacing and `R` = 8.8 mm give 44 voxels per side, so 2·44 + 3 = 91, plus the AABB.

### 2.4 215-3 — uncertified disclosure — PASS
Line 3 on an uncertified run reads: `Mặt nạ xương chưa được chứng nhận nên các số đo chưa được so sánh với ngưỡng (không ngầm định PASS hoặc FAIL); Giả định: … — cần bác sĩ xác nhận.` (L2371-2374). `thresholds_evaluated` is bound to `certified`, and the tamper check enforces this (L2255).

### 2.5 X-2 — closed display map and FAIL fallback — PASS
- `_a215_REASON_DISPLAY` (L1007-1017) is a closed map.
  - It covers all 6 `SOCKET_ENGAGEMENT_FAILURE_REASONS` plus the 3 adapter codes (verified with `set(...) <= keys`).
  - Every code passes F06 when embedded inline.
- An unmapped reason, a `/ \ µ μ` character, or an F06 rejection on any line leads to `_a215_FAIL_QC_STATUS` when the verified status is FAIL (L2331-2333, L2394-2407).
- `UNKNOWN (QC_UNAVAILABLE)` is kept for `None`, `error_code` and tamper cases.
- Real-data check: a single `real_lower` bundle carrying **all 5 upstream FAIL reasons** together with the adapter reasons renders line 1 as `FAIL · …`.

### 2.6 X-3 — exception wrapping — PASS
- `_a215_WRAP_ERRORS` (L1040-1050) is: `SocketEngagementError`, `PhiF06GuardError`, `FrameError`, `ValueError`, `TypeError`, `ArithmeticError`, `LookupError`, `AttributeError`, `RuntimeError`.
  - `RuntimeError` also covers `SocketEngagementStepError`.
  - There is no bare `Exception`, and `MemoryError` is not caught.
- Every wrap site re-raises a static code `from None`.
- Probe: a pose property raising `RuntimeError`, `KeyError`, `ZeroDivisionError`, `AttributeError` or `TypeError` with the payload `"SECRET_PHI_ECHO"` always yields `socket_engagement_qc: INVALID_POSE`, with **no echo**.

### 2.7 X-4 — assumed metrics — PASS
- The bundle carries `buccal_plate_assumed`, `buccal_jumping_gap_assumed` (true when there is no void or the buccal direction is assumed) and `palatal_engagement_assumed`.
- The formatter re-derives each flag and rejects a mismatch (L2251-2257).
- Assumed metrics render as `chưa đo (…giả định)`.
- Tamper probes, each of which returns `UNKNOWN (QC_UNAVAILABLE)`:
  - status forged to PASS
  - plate-assumed flip
  - gap-assumed flip
  - `thresholds_evaluated` flip
  - adapter reasons dropped together with their flags
  - a diagnostics metric edited
  - a `qc` object swapped from the PASS bundle
  - a disclaimer containing `/`

### 2.8 Hardened zero-echo preset loader — PASS
Code at L1231-1484. Probe results:

| Input | Result |
|---|---|
| Direct symlink | `SYMLINK_PATH_REJECTED` |
| Symlinked parent dir | `SYMLINK_PATH_REJECTED` |
| `bytes` path | `INVALID_PRESET_PATH` |
| PathLike returning `bytes` | `INVALID_PRESET_PATH` (`type(raw) is str` check) |
| More than 65,536 B | `PRESET_FILE_TOO_LARGE` |
| `NaN` | `NON_FINITE_JSON_CONSTANT` |
| Duplicate key | `DUPLICATE_JSON_KEY` |
| PHI-like disclaimer | `DISCLAIMER_POLICY_REJECTED` |
| `/` in disclaimer | `DISCLAIMER_POLICY_REJECTED` |
| `preset_id="SECRET PHI"` | `INVALID_PRESET_ID` (not echoed) |
| `preset_source="bsr_observed"` | `INVALID_PRESET_SOURCE` |
| FIFO | `NOT_REGULAR_FILE` |
| Directory | `NOT_REGULAR_FILE` |
| Relative path | Loads |

- `O_NOFOLLOW` is used, plus a `(st_dev, st_ino)` check comparing lstat with resolve and lstat with fstat, and a bounded read loop.
- At load time, `validate_clean_identifier(ascii_only=False, max_len=1024)` runs on `disclaimer_vi`, and the formatter runs it again.

### 2.9 F06 sweep — PASS
Every line of the PASS, uncertified-UNKNOWN and FAIL outputs passes `validate_clean_identifier(ascii_only=False, max_len=1024, allow_iso_utc=False, allow_dicom_geometry_keys=False)`, and none contains `/ \ µ μ`.

---

## 3. Test runs (independent)

| Run | Result |
|---|---|
| `.venv/bin/pytest -o addopts="" -q tests/test_v2_215_adapter_socket_engagement_qc.py tests/test_v2_111*.py tests/test_wave20_geom_p1_metal_locator_socket_mesh.py` (with `PYTHONPATH=$PWD:$PWD/slicer/ImplantVN` and both demo env vars) | **100 passed**, 0 skipped, 77 s |
| `-k real_cases -rs` | **2 passed**, not skipped: `real_lower` 8.87 s, `real_upper` 3.33 s (3–4 evaluations each) |
| `test_wave20_geom_p1…` with pydicom blocked | **13 passed** |
| Independent probe script (`/tmp/a215_probe/probe.py`, outside the repo) | All checks above as reported |
| PythonSlicer 3.9.10, UTF-8, unregistered standalone, `real_lower` + `real_upper` | Ran cleanly (§2.3) |

Verification level: synthetic phantoms, plus the venv on `real_lower`/`real_upper`, plus **PythonSlicer 3.9.10 on `real_lower`/`real_upper`**. It has **not** been run on Windows and has **not** had clinical sign-off. The output is still `ESTIMATED · draft_ai · cần bác sĩ xác nhận`.

## 4. Pass/fail reasoning
There are no P0 or P1 findings:
- Diff hygiene is exact.
- The pre-existing 707 lines are byte-identical.
- The adapter cannot produce PASS when any of these hold:
  - the mask is uncertified
  - the socket void is unsegmented
  - the buccal direction is assumed
  - the collar is assumed
  - the ROI is empty
- An honest FAIL is never masked as UNKNOWN.
- Assumption-derived metrics are not shown as measured.
- Tampering always degrades to UNKNOWN.
- The crop is numerically identical to the uncropped upstream (|Δ| ≤ 2.2e-14 mm), including under rotated and anisotropic grids, and makes the 136 M-voxel `real_lower` run in under 0.5 s.

The three P3 items are optional polish. **VERDICT: PASS.**
