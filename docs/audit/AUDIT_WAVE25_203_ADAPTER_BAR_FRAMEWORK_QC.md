# AUDIT — Wave 25 Slice 6 `#203 ADAPTER-BAR-FRAMEWORK-QC` (V2-159 chairside adapter)

- **Audited SHA:** `00f878d9` (`team/WAVE25-ADAPTER-BAR`, implementer `Gemini 4 Neon High`)
- **Base `main` SHA:** `ff86e5dd` (merge-base verified)
- **Auditor:** Claude Opus 5.5 High · gpro2 Claude pool (independent cross-ecosystem Step 5 audit)
- **Date:** 2026-12-19
- **Mode:** Read-only on code and tests. This report is the only file written, and it is not committed.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 4**

All Step 2 overrides are implemented and were verified independently at runtime. That covers `203-1` (the critical "no forged Sheffield PASS" rule), `203-2`, `203-3`, `203-4`, `X-1` and `X-2`. Diff hygiene is clean, and the targeted suite passes (141/141). My own 50+ adversarial probes found no P0, P1 or P2 issue. The four P3 items below are informational or follow-ups and do not block the merge.

---

## 1. Findings

| ID | Sev | Location | Finding | Recommendation |
|---|---|---|---|---|
| P3-1 | P3 | `tests/test_v2_203_adapter_bar_framework_qc.py:683-686`; engine `ivn/bar_framework_qc.py:95,309` | The `203-4` test uses **exactly** collinear sites (31 at `(0,0,0)`), not *nearly* collinear ones. The engine raises `degenerate support polygon or AP spread` only when the spread is below `_MIN_SPAN_LEN_MM = 1e-6` mm. In my probe, 32/31/41 with an AP spread of 0.05, 0.5, 1.0 or 2.0 mm and **no cantilever** evaluates normally: `UNKNOWN` when the Sheffield gap is unmeasured, `PASS` when it is measured. Adding any cantilever gives `FAIL` (`CANTILEVER_RATIO_EXCEEDED`). So there is no false PASS on any metric the engine evaluates. The Step 2 premise ("nearly collinear ⇒ engine raises") is imprecise. The adapter maps the engine's raise correctly (static code, `__cause__ is None`). | Wave 26 (engine is feature-frozen): consider a minimum AP-spread gate, or a disclosure for straight-line 3-implant frameworks. Rename the test docstring to say "exactly collinear". |
| P3-2 | P3 | `bar_framework_step.py:856` (`@_dataclass(frozen=True)` with `from __future__ import annotations`) | A standalone `spec_from_file_location` load must register `sys.modules[name]` **before** `exec_module`. Otherwise `dataclasses._is_type` raises `AttributeError` (reproduced on Py 3.14). This is the documented importlib recipe. The test does it (`:830`), and the accepted precedent `crown_implant_ratio_step.py:667` has the same property. | Informational. Keep the recipe in the Wave 26 `ivn/preset_io.py` consolidation note. |
| P3-3 | P3 | `tests/...:867-943` | Real-case evidence is a `.venv` pytest that builds a **synthetic All-on-4 arch at offsets anchored on the real `real_lower`/`real_upper` mesh centroid** (both ran, 2/2 passed, not skipped). It is not run under PythonSlicer, and the adapter is not yet wired to a panel. Verification level: *synthetic geometry anchored on real bundles*. It is **not** Slicer-level and not clinical. | The Lead should record this level in metrics/DONE and not treat it as `REAL_CASES` Slicer evidence. The gate and DONE files are outside the 3-file diff and were not audited here. |
| P3-4 | P3 | `bar_framework_step.py:1281-1283`; `:1810-1881` | (a) `_coerce_adapter_float` matches NumPy scalars with `__module__.startswith("numpy")`, which a fake module such as `numpy_x` also satisfies. The impact is negligible because the value still goes through `float()` and `isfinite`. (b) The formatter re-derives the 203-1 downgrade from `diag` plus the bundle's `sheffield_gap_measured` flag. It rejects every partial tamper I tried, but a fully forged in-process bundle (`measured=True`, `status=PASS`, reasons `()`) is trusted, because the flag cannot be verified from the dict. This is not reachable through `evaluate_multi_implant_bar_framework_qc`. | Optional: use `== "numpy"` or a `numpy.` prefix. Defense-in-depth only. |

No P0, P1 or P2 findings.

---

## 2. Checklist Verification

### 2.1 Exact SHA and diff hygiene: PASS
- `git rev-parse --short HEAD` → `00f878d9`. `git merge-base HEAD ff86e5dd` → `ff86e5dd`. There is one commit.
- `git diff --numstat ff86e5dd..HEAD`: `config/presets/bar_framework_qc_ivn.json` +34/-0, `bar_framework_step.py` +1221/-0, `tests/test_v2_203_adapter_bar_framework_qc.py` +943/-0. These are exactly the 3 allowed files.
- `bar_framework_step.py` lines 1–758 are untouched: the hunk is `@@ -756,3 +756,1224 @@` and there are 0 removed lines. All new code is appended from `:759`.
- `tests/contracts/`: 0 changes.
- `import re` and `re.compile`: 0 in the module, checked by AST walk and grep. The only `"re.compile"` string in the diff is the guard assertion itself (`test:800`).
- `ast.parse(..., feature_version=(3, 9))` succeeds.
- Standalone `spec_from_file_location` load (with `sys.modules` registration, see P3-2) loads the default preset.

### 2.2 Clinical honesty, `203-1` (CRITICAL, no forged Sheffield PASS): PASS
- `bar_framework_step.py:1605-1610`: `measured_sheffield_gaps_um is None` ⇒ `sheffield_gap_measured=False`, with the per-site gap equal to the pinned assumed value.
- `:1734-1746`:
  - Engine `FAIL` → `FAIL` (engine reasons kept, plus `adapter_reasons=("SHEFFIELD_GAP_UNMEASURED",)`).
  - Unmeasured engine `PASS` → **`UNKNOWN`**, `passed=False`, `failure_reasons=("SHEFFIELD_GAP_UNMEASURED",)`.
  - Only an explicit measurement can produce `PASS`.
- Formatter `:1860-1881` re-derives the downgrade independently. `:1921-1925` renders `UNKNOWN (SHEFFIELD_GAP_UNMEASURED)` on line 1, and line 3 says "khe hở Sheffield 0.0 um là giả định CHƯA ĐO thực tế".
- Loader `:1192-1196` pins `assumed_sheffield_passive_gap_um == 0.0`; any other value raises `ASSUMED_SHEFFIELD_GAP_MUST_BE_ZERO`. Formatter `:1905` also rejects an unmeasured bundle whose `max_sheffield_gap_um != 0.0`.

### 2.3 `203-2` (coping/MUA assumption, `r_out <= r_sc`): PASS
- `:1587-1590`: `r_out <= r_sc` (also non-finite or > 50) raises the static `COPING_RADIUS_NOT_GREATER_THAN_SCREW_CHANNEL`. Probe: d = 2.2 mm (equal) and d = 2.0 mm (less) both raise. `format(None, error_code=…)` gives `UNKNOWN (QC_UNAVAILABLE)`.
- Line 3 (`:1956-1961`) says: "hình học mũ chụp (coping) và trụ đa đơn vị (MUA) là giả định (mũ chụp mô phỏng trực tiếp trên bệ implant …, không trên MUA, kênh vít 1.10 mm)". The disclaimer (`json:10`) carries the same text.
- d = 3.5 mm gives a safe-side `FAIL COPING_COLLAR_WALL_TOO_THIN`, as Step 2 predicted.

### 2.4 `203-3` (tuple identity, cantilever, arch, duplicates, bounds, custom order): PASS
- `SEG-*` endpoints use `ordered_copings[idx].platform_lps` (`:1650-1656`), never recomputed values.
  - I captured the specs passed to `_EVAL_BAR_QC`: every fixed segment's start and end **value-equals** a coping `platform_lps`.
  - Object identity is not kept, because the engine's own `__post_init__` re-coerces both specs (`ivn/bar_framework_qc.py:468-476`).
  - The engine's `_check_supports` (`:318-323`) looks up a dict by value, so this meets the Step 2 wording "same tuple objects **or values**".
- Cantilever `end_lps ∉ platform_set` is enforced (`:1453-1454`). Probe with a 6 mm cantilever at each end: both ends are off-platform.
- Mixed upper and lower arch → `MIXED_ARCH_FDI_REJECTED` (`:1566`).
- Duplicate FDI → `DUPLICATE_SITE_ID` (`:1569-1572`).
- Fewer than 3 sites → `AT_LEAST_3_IMPLANTS_REQUIRED`; more than 16 → `TOO_MANY_IMPLANTS` (bounded iteration, `:1524-1530`).
- Mixing FDI and custom IDs → rejected. Deciduous FDI 75 → `INVALID_PERMANENT_FDI`.
- FDI input is order-invariant (reversed input gives the same `ordered_site_ids`).
- Custom string IDs keep the caller's order `('A','C','B','D')`, and line 3 says "thứ tự kết nối thanh theo trình tự đầu vào tùy chỉnh". This phrase is absent in FDI mode.

### 2.5 `203-4` (collinear → zero-echo `UNKNOWN`): PASS (see P3-1)
- An engine `BarFrameworkQCError` containing degenerate/support/coincident maps to the static `DEGENERATE_SUPPORT_GEOMETRY` (`:1723-1729`), with `from None` (`__cause__ None`, `__suppress_context__ True`). Exactly collinear 32/31/41 raises as expected.

### 2.6 Hardened preset loader and PHI/F06 guard (`X-1`, `X-2`): PASS
- **`parents[4]`** (`:779-781`) resolves to the repo root.
- **Verbatim copy:** AST diff of `_is_macos_root_alias`, `_assert_not_symlink_or_junction`, `_assert_no_symlink_chain` and `_read_regular_preset_text` against `crown_implant_ratio_step.py` shows only alias renames (`_os_mod`, `_stat_mod`, `_Path`, `_sys_mod`) and message-prefix renames. The copy includes:
  - the lexical relative-path walk, then the anchored absolute walk;
  - the darwin `/var`, `/tmp`, `/etc` exemption;
  - `O_NOFOLLOW`;
  - `lstat`, `resolve(strict)`, `lstat` and `fstat` checks for a regular file within 65536 bytes;
  - the `(st_dev, st_ino)` TOCTOU triple check;
  - a bounded read and UTF-8 decode.
- **Path types:**
  - A `bytes` `PathLike` → static `INVALID_PRESET_PATH`, with no echo of `/etc/passwd`.
  - Raw `bytes` → `INVALID_PRESET_PATH`.
  - A missing path containing a PHI-like name → `UNREADABLE_PRESET_FILE`, no echo.
- **Rejections probed:** leaf symlink, parent-directory symlink and relative parent symlink → `SYMLINK_PATH_REJECTED`. A directory, an oversize file (70 kB) and an extra `parameters` key are rejected too.
- **Exact key sets:** top level 11, `assumptions` 10 (`:800-813`), `parameters` 9 (equal to `_THR_FIELDS`).
- **Module-bound callables:** `_JSON_LOADS` (`:775`) and `_EVAL_BAR_QC` (`:772`). With `ivn.bar_framework_qc.evaluate_bar_framework_qc` and `json.loads` monkeypatched, the adapter still returns a correct result.
- **Disclaimer:** contains "0.0 um", no `/`, `\`, `µ` or `μ`, and passes `validate_clean_identifier`.
  - Injecting `HU 500`, `GV 400`, `Misch D2`, `mật độ xương`, `bone density`, `cortical`, `Lekholm`, `Zarb`, `BMD`, `calibrated`, `hounsfield`, `mineral` or `1/2` into the disclaimer gives `DISCLAIMER_POLICY_REJECTED`.
- **Status-line sweep:** every formatted status line, across six bundle variants (unmeasured, measured PASS, cantilever FAIL, gap FAIL, thin-wall FAIL, custom order), contains 0 banned tokens (substring and `\b(HU|GV|D[1-5])\b`), 0 `/` and 0 `µ`/`μ`. The formatter also re-validates every line (`:1963-1977`).
- **ReviewGraph:**
  - A real `ReviewGraph` is accepted with `mutated False`, and `pickle(rg.__dict__)` is byte-identical afterwards.
  - A spoofed `class Evil(ReviewGraph)` raises `review_graph: INVALID_GRAPH_OR_LOG_DESCRIPTOR`, and its `__dict__` is unchanged (`type(rg) is` check at `:213`).
- **PHI echo:** a PHI site ID (`"Nguyen Van A 0901234567"`) gives `sites: INVALID_SITE_ID`, and a PHI `case_tag` gives `case_tag: INVALID_CASE_TAG`. Neither echoes the input.

---

## 3. Runtime Verification Log

Environment: `IMPLANTVN_DEMO_BUNDLE_DIR=IVN_EXTERNAL_SAMPLES_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, shared `.venv` (Python 3.14.6). `import ivn` resolves to `…/AUDIT-WAVE25-203/ivn/__init__.py`, i.e. the audited worktree.

```
$ python -m pytest -q tests/test_v2_203_adapter_bar_framework_qc.py tests/test_v2_159_bar_framework_stiffness_and_passivity_qc.py
141 passed in 41.88s
$ python -m pytest -q -rs tests/test_v2_203_adapter_bar_framework_qc.py -k real_clinical
2 passed, 32 deselected   (real_lower + real_upper mounted, not skipped)
```

Adversarial probe (`scratch/probe203.py`, outside the repo; fixture is a 4-site mandibular arch 36/33/43/46, spans ≤ 16 mm, AP spread 13 mm):

| Probe | Result |
|---|---|
| Unmeasured, engine PASS | `diag=PASS` → bundle `UNKNOWN`, `passed=False`, adapter reason `SHEFFIELD_GAP_UNMEASURED`; line 1 shows `UNKNOWN (SHEFFIELD_GAP_UNMEASURED)` |
| Measured `[10,20,5,0]` | `PASS`; line 1 `: PASS ·` |
| Measured map with 80 µm at 33 | `FAIL (SHEFFIELD_PASSIVE_GAP_EXCEEDED)` |
| Unmeasured with 25 mm cantilever | engine `FAIL` stays `FAIL`; adapter reason kept; line 3 says "CHƯA ĐO" |
| Tampered bundle (status forced to PASS, or measured flag flipped alone) | formatter → `UNKNOWN (QC_UNAVAILABLE)` |
| Fully forged in-process bundle | trusted (P3-4b, not reachable through the adapter) |
| Preset with non-zero assumed gap; symlinks (leaf, parent, relative); oversize; directory; extra key; 12 F06 tokens; slash | all rejected with static codes |
| `bytes` PathLike and raw `bytes` | `INVALID_PRESET_PATH`, no echo |
| d = 2.2 and d = 2.0 mm | `COPING_RADIUS_NOT_GREATER_THAN_SCREW_CHANNEL` |
| d = 3.5 mm | `FAIL COPING_COLLAR_WALL_TOO_THIN` |
| Segment endpoints vs platforms | value-equal for all fixed segments; cantilever ends off-platform |
| Mixed arch, duplicate FDI, <3, >16, FDI + custom, FDI 75 | all rejected |
| Order | FDI permutation-invariant; custom order kept and disclosed |
| Exactly collinear 32/31/41 | static `DEGENERATE_SUPPORT_GEOMETRY`, `__cause__ None` |
| Near-collinear 32/31/41 (0.05–2 mm) | evaluated (P3-1); with a cantilever → `CANTILEVER_RATIO_EXCEEDED` |
| F06 / slash / µ sweep, 6 bundle variants plus disclaimer | 0 hits |
| ReviewGraph (real and spoofed subclass) | real: unmutated; spoofed: raises, unmutated |
| Monkeypatch of engine and `json.loads` | ignored (module-bound) |

---

## 4. Pass/Fail Reasoning

The critical Rule 5 hole from Step 2 (`203-1`) is closed, with the fix both in the adapter (`:1734-1746`) and re-checked in the formatter (`:1860-1906`):
- An unmeasured Sheffield gap can no longer produce `PASS` through the API, either in the bundle dict or in the Vietnamese status line.
- An engine `FAIL` is never weakened.
- The preset pins the assumed gap at `0.0`.

The other required behaviours are present and verified at runtime:
- **Geometry:** `r_out ≤ r_sc` fails closed; FDI arch, duplicate and bound rules are enforced; segment endpoints reuse the exact `platform_lps` values; cantilever ends never sit on a platform.
- **Disclosures:** the coping/MUA assumption, the custom caller order and the unmeasured gap.
- **Loader and output safety:** the hardened loader is a verbatim copy of the crown loader; output is zero-echo, F06-clean and slash/µ-free; `ReviewGraph` is accepted only as the exact type, and is never mutated.

The diff touches only the 3 allowed files, leaves lines 1–758 and `tests/contracts/` untouched, and has no `re` import.

The remaining items are P3 only: the engine's degeneracy threshold versus the "nearly collinear" wording, the standard importlib recipe, the stated verification level, and a NumPy type-check nit. **0 P0 and 0 P1 ⇒ VERDICT: PASS.**
