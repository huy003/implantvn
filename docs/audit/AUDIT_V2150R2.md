VERDICT: FAIL
Audited Commit SHA: 18e39ba1
P0: 0 | P1: 1 | P2: 1 | P3: 0

**Hold merge.** R3 (`18e39ba1`, inspected in `AUDIT-V2150` HEAD `75b4dc9c` which preserves only `AUDIT_V2150.md` and `AUDIT_V2150R.md`) passes 138/138 tests on both runtimes, passes all static/WP gates with 0 edits to `tests/contracts/`, `ivn/phi_f06_guard.py`, or `ivn/review.py`, and cleanly closes `AUDIT_V2150R` P1-2 and P2-1 plus every hostile `#134 ReviewGraph` mutation from P1-1. However, R3 introduces a blocking P1 regression in `_check_review_layouts()` where `copy.deepcopy` of any populated `ReviewGraph` permanently breaks `occlusal_plane_symmetry_diagnostics` for the rest of the Python process on both runtimes, alongside a P2 TitleCase glued-HU bypass.

## Closure Matrix (`AUDIT_V2150R` → R3 `18e39ba1`)

| Prior Finding | Status | Notes |
|---|---|---|
| P1-1 (`step.py`) `#134 ReviewGraph` pinning & field validation | **REGRESSION → OPEN (P1-1)** | All hostile mutations (extra `_AuditLogList.__dict__` keys, deleted/`None` `__delitem__`, non-descriptor overrides, `__iter__`/`__len__`/`_owner` hooks, bad `_graph_nonce`, corrupt containers, `g.a` key/ID mismatch, log/event/artifact tampering, `str` subclasses) are now rejected on both runtimes; valid empty/populated/`None` pass unmutated. **Regression:** `copy.deepcopy(populated_graph)` triggers stdlib `copyreg._slotnames(Artifact)`, inserting `'__slotnames__': []` into `Artifact.__dict__` and causing `_check_review_layouts()` to reject the clone, the original graph, and all subsequent fresh `ReviewGraph()` instances with `review_graph: INVALID_CLASS_LAYOUT`. |
| P1-2 (`qc.py`, `step.py`) VN-safe F06 / DICOM identifier guard | **CLOSED** (follow-up P2-1) | All clean Vietnamese controls (`khu_1`, `thu_2`, `phu_1`, `nhu_1`, `chu_vi_1`, `thu_nghiem_1`, `Răng_16_đỉnh_múi`, `ARCH-U1`, `exam_123`) pass; all required glued-HU (`sitehu`, `sitehu_850`, `jawhu`, `jawhu_850`, `jawhu_mean`, `cresthu`, `barhu_850`) and DICOM (`0x0002\|0x0003`, `0x3006,0x0024`) markers are rejected zero-echo across `case_id`/`landmark_id`/`case_tag` even after mutating module globals (`_DICOM_TAG`/`_GLUED_F06` bound via default args). TitleCase glued-HU tracked below as P2-1. |
| P2-1 (`qc.py`, `step.py`) Vertical diagonal plane SE(3) flip | **CLOSED** | `abs(vt[2, 2]) > _GEOMETRY_EPS` cleanly rejects vertical diagonal plane `n_las=(1/√2, 1/√2, 0)` across 24 random SE(3) poses (translations up to ±1000 mm, `max_cant=max_pitch=90°`) with identical `('FAIL', None, None, None, ('INSUFFICIENT_ARCH_LANDMARKS',), 'FAIL')` on both 3.14.6 and 3.9.10 (0 flips). Normal tilt controls (`1.5°` PASS, `8.0°` FAIL) remain SE(3)-invariant and unloosened. |

## Open Findings

1. **P1-1 · `copy.deepcopy` on any populated `#134 ReviewGraph` permanently bricks `_check_review_layouts()` process-wide (`slicer/ImplantVN/ImplantVNLib/logic/occlusal_plane_symmetry_step.py:84-99,834-849`).**
   - `_storage_layout(_ORIG_ARTIFACT)` snapshots `dict(vars(Artifact))` at import time, before CPython's stdlib `copyreg._slotnames(Artifact)` lazily caches `'__slotnames__': []` into `Artifact.__dict__`.
   - On the first `copy.deepcopy(populated_review_graph)` (or `copy.deepcopy(Artifact(...))` / `pickle` of `Artifact`), `Artifact.__dict__` gains `'__slotnames__': []`, causing `_check_review_layouts()` (`namespace.keys() != originals.keys()`) to raise `OcclusalPlaneSymmetryStepError: review_graph: INVALID_CLASS_LAYOUT` on the deepcopied graph, the original valid graph, AND every brand-new `ReviewGraph()` for the remainder of the process.
   - Reproduced independently on both `.venv` Python 3.14.6 and headless `PythonSlicer` 3.9.10 (`DIFF_AFTER_DEEPCOPY: [('Artifact', {'__slotnames__': '[]'}, [], {})]`; `POST_DEEPCOPY clone/orig/fresh_empty` all raise `INVALID_CLASS_LAYOUT`). The same lazy `__slotnames__` cache also applies to `copy.copy(ReviewGraph())` / pickling.
   - *Fix*: In `_check_review_layouts()`, permit an optional lazy CPython `"__slotnames__"` entry on `base` ONLY when it was absent from `originals`, is a plain `list`, and equals `[]` (`type(val) is list and len(val) == 0`), while still rejecting any non-empty, non-list, or descriptor `"__slotnames__"` injection (or any mutation of other keys). Add a fresh-subprocess regression test that imports `occlusal_plane_symmetry_step` first, builds a populated `ReviewGraph`, calls `copy.deepcopy(g)`, and verifies the clone, original, and a new `ReviewGraph()` all attach and pass.

2. **P2-1 · TitleCase glued-HU compounds bypass `_GLUED_F06` (`ivn/occlusal_plane_symmetry_qc.py:148-162`).**
   - `_GLUED_F06` uses `(?-i:(?<![A-Za-z])(?!(?:[cknpt]|arc)hu(?![a-z]))[a-z]{2,}(?:hu|gv)(?:[\s_.-]*\d+|(?![a-z])))` on non-casefolded text, while upstream `ivn/phi_f06_guard.py` only checks camelCase `(?<=[a-z])Hu` and uppercase tokens.
   - Reproduced on `.venv` 3.14.6: `Sitehu`, `Sitehu_850`, `Jawhu`, and `Jawhu_850` pass `qc.case_id`, `qc.landmark_id`, and `step.case_tag` (whereas `sitehu`, `SITEHU`, and `SiteHu_850` are rejected).
   - *Fix*: Match leading optional uppercase `[A-Za-z][a-z]+(?:hu|gv)` with a matching case-insensitive Vietnamese/arch exclusion `(?!(?:[cknptCKNPT]|[aA]rc)hu(?![a-z]))` so TitleCase `Sitehu`/`Jawhu_850` are rejected zero-echo while `Khu_1`/`Thu_2`/`Phu_1`/`Nhu_1`/`Chu_vi_1`/`Archu` remain allowed.

## Verification Summary

- **Git & Scope**: `git diff --stat ebfa0ac4..18e39ba1` touches 4 files (`qc.py`, `step.py`, `test_v2_150...py`, `V2-150_DONE.md`); `git diff --stat main..18e39ba1` touches only those 4 files; `git diff --stat 18e39ba1..HEAD` adds only `AUDIT_V2150.md` and `AUDIT_V2150R.md`; `0` edits in `tests/contracts/`, `ivn/phi_f06_guard.py`, or `ivn/review.py`; `git diff --check main..HEAD` clean.
- **Static & WP Gates**: Python 3.9.10 native `ast.parse` via `PythonSlicer` passed (3/3 changed `.py`); `scripts/check_portability.py ivn slicer scripts` (0 violations); `scripts/check_windows_readiness.py ivn slicer scripts` (330 files, 0 findings); `scripts/check_wp_gate.py --wp V2-150 --base main` (OK).
- **Dual-Runtime Pytest** (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR` & `IVN_EXTERNAL_SAMPLES_DIR` → `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, `PYTHONPATH` resolving `ivn.__file__` to `AUDIT-V2150/ivn/__init__.py`):
  - `.venv` Python 3.14.6 (`-q -n 1`): **138 passed in 17.12s** (0 skipped).
  - Headless `PythonSlicer` 3.9.10 (cached uv archive pytest 8.4.2, zero installs, `-q -o addopts=""`): **138 passed in 36.36s** (0 skipped).
- **Independent Dual-Runtime Adversarial Probes**: Confirmed P1-1 hostile closures + P1-1 populated-`ReviewGraph` `deepcopy` `__slotnames__` regression, P1-2 VN controls + required hostile zero-echo + immutable bindings + P2-1 TitleCase bypass, and P2-1 vertical diagonal SE(3) closure + normal tilt controls across both 3.14.6 and 3.9.10.
- **Verification Tier**: **Synthetic + local headless demo smoke only** (not GUI, Windows, or clinical validation).
