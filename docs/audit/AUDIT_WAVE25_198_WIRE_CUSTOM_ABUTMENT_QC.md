# AUDIT — Wave 25 Slice 1 `#198 WIRE-CUSTOM-ABUTMENT-QC` (Step 5, cross-ecosystem)

- **Audited SHA:** `8ead8dd0` (`team/WAVE25-WIRE-CUSTOM-ABUTMENT`, implementer Gemini 4 Neon High)
- **Base `main`:** `ff86e5dd`
- **Auditor:** Claude Opus 5.5 High · gpro2 Claude pool
- **Date:** 2026-12-19
- **Mode:** read-only code audit + independent runtime probes. I changed no code or tests and made no commit.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 2 | P3: 4**

**Verification level:** synthetic tests + adapter runs on the `real_lower`/`real_upper` IOS meshes (.venv). I did NOT run `ProstheticPanel` end-to-end in PythonSlicer on the real bundles. Per the Lead, `test_v2_137` passes in PythonSlicer, but I did not re-run it. This is not clinical acceptance.

---

## 1. Diff hygiene

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `8ead8dd0` ✅ |
| `git diff --stat ff86e5dd..HEAD` | Only the 4 allowed files changed (+2253 / −4) ✅ |
| `custom_abutment_step.py` lines 1–865 | Byte-identical to base (`diff <(git show ff86e5dd:…) <(head -n 865 …)`); the only hunk is `@@ -865,0 +866,909`. Line 756 `_ReviewGraph` is NOT edited (Trim 1) ✅ |
| `_on_collision`, `_drop_crown`, `_watch_ios`, `_unwatch_ios`, `_on_ios_change` | Method bodies identical to base ✅ |
| `tests/contracts/` | 0 changes ✅ |
| `"import re"` / `"re.compile"` in the step file | 0 occurrences. Helpers such as `registered_ios_key` stay in the panel (X-4) ✅ |
| Py3.9 AST (`feature_version=(3,9)`) on step, panel and test | Clean ✅ |

## 2. Clinical overrides 198-1..198-7

| ID | Verdict | Evidence |
|---|---|---|
| 198-1 | ✅ | `prosthetic_panel.py:527-533` `_registered_ios_gingival_mesh` uses only `self._ios_provider()` and requires `registered_ios_key(model) is not None` and `model.GetScene() is not None` before `mesh_from_model_node`. The auto branch caches the IOS mesh only under the same condition (`:819-821`). The new code never reads `"Mesh trụ mài"`. Missing IOS gives `MISSING_REGISTERED_IOS` → `UNKNOWN (QC_UNAVAILABLE) · chưa có bề mặt nướu IOS đã ghép` (`:891-897`, `custom_abutment_step.py:955-959`). |
| 198-2 | ✅ | `custom_abutment_step.py:1639` sets `margin_curve_lps=()` unconditionally. `presenter.state.margin` and `last_margin_preview` are not read; the test plants a stale margin and asserts `== ()`. The cuff height is disclosed as `cổ nướu danh định 1.5 mm (không dùng đường viền khép kín)` (`:1765`). |
| 198-3 | ✅ | Panel `:866-872`: only an `int` FDI in the valid permanent set counts as confirmed. Step `:1604-1611`: an unconfirmed FDI forces `is_esthetic_zone=True`, disclosed as `FDI chưa xác nhận` and `vùng thẩm mỹ bật mặc định…` (`:1745,1769`). The illustrative 46/16 fallback (`:823`) only drives the draft crown shape; it never reaches the QC. |
| 198-4 | ✅ | `:1545-1548` sets `idx_geom = preset.default_indexing_geometry`, guarded by a raise and an `assert != "non_engaging"`. The loader rejects `non_engaging` (`:1263`). `indexing_radial_clearance_mm=None` (`:1638`). The real-bundle test (`test_v2_198:1126-1127`) asserts `status != "PASS"` and `INDEXING_CLEARANCE_UNVERIFIED ∈ reasons` on both bundles. |
| 198-5 | ✅ | `crop_gingival_mesh_roi` (`:1435-1497`) is pure numpy. It keeps a face only when all 3 of its vertices are inside the ROI (`:1489`), compacts with `np.unique` only, and does no welding or repair. Padding below 3.5 mm is rejected in both the crop and the loader. With `margin=()` the max margin radius equals `platform_radius`, so `r_limit = r + ≥3.5` holds. Upstream topology errors map to `EVALUATION_FAILED` and then to panel `QC_UNAVAILABLE`, with no retry. |
| 198-6 | ✅ | `manual_axis_origin = manual_axis is not None or pose is None` (`:874`) sets diameter to `None`, so the step derives the radius from the Ti-base mesh base band (`:1576-1581`). My probe on an r=2.25 cylinder measured 2.25. The case is disclosed as `tâm platform theo trục chọn tay`. `axis_lps is None` gives `QC_UNAVAILABLE` (`:898`). |
| 198-7 | ✅ | The 3 fields are added to the `leaving_step` OR-list (`:1028-1030`) and cleared in `refresh` (`:1041`), `dispose` (`:992`) and at the start of `_on_tibase` (`:792`). `_tibase_node`, `_tibase_auto`, `keep_auto_tibase_watch` and `_ios_observers` are not changed. The graph is attached only via `type(rg) is _REVIEW_GRAPH_CLS` (`:865`) and is not mutated. |

## 3. X-1 / X-2 preset loader and F06

- **Path walk:** `parents[4]` resolves to `config/presets/custom_abutment_qc_ivn.json`. The loader walks the lexical chain for symlinks and junctions (darwin `/var` `/tmp` `/etc` exempt), lstats the resolved leaf, opens with `O_NOFOLLOW`, checks `fstat` for a regular file, and caps reads at 65536 bytes. This mirrors the #197 reference (`crown_implant_ratio_step.py:785-831`).
- **JSON parsing:** the module-bound `_JSON_LOADS` uses `parse_constant` and a duplicate-key `object_pairs_hook`.
- **Key sets:** exactly 11 top-level keys, 5 `assumptions` keys and 7 threshold keys.
- **Value checks:** exact-type float checks, rejecting `bool`, NaN/Inf and `-0.0`.
- **Disclaimer:** must pass `validate_clean_identifier(ascii_only=False, max_len=1024)`.
- **X-2:** `tuple(float(x) for x in v)` is used for the spec vectors (`:1626-1627`). Numpy vectors and scalars are accepted, and boolean arrays are rejected.
- **F06:** `disclaimer_vi`, all 9 `_ALLOWED_REASONS` codes, 24 formatter permutations (each with every reason), both error lines, and the panel status lines all pass the F06 guard and contain no `/`.

## 4. Runtime verification (independent)

- **`.venv` pytest:** `test_v2_198` + `test_v2_137` + `test_v2_197` gave **137 passed in 117 s**. Real bundles were mounted; nothing was skipped. I also ran `test_v2_198` alone with `-o addopts=""` (result in §6).
- **Probe `probe_198.py`, all PASS:**
  - F06 sweep
  - unconfirmed FDI 46 → esthetic
  - invalid FDI (`True`, `46.0`, `19`, `50`, `0`, `np.int64`) rejected
  - perfect synthetic geometry gives `UNKNOWN [INDEXING_CLEARANCE_UNVERIFIED]`
  - spoofed `ReviewGraph` subclass and `SimpleNamespace` rejected at the step layer
  - a real `ReviewGraph` is not mutated
  - a straddling face is dropped while a non-manifold edge inside the ROI is kept (no repair)
  - padding <3.5 rejected
  - tampered presets rejected with zero echo: pad 3.4, `non_engaging`, `mật độ…D1`, `cortical`, `/`, extra key, bool param, missing key
  - symlinked leaf, symlinked parent (absolute and relative), oversize file and directory all rejected
  - manual-axis radius derivation
  - bool, NaN or zero axis rejected
- **Probe `probe_198_panel.py`, all PASS:**
  - (A) IOS present and in scene but unregistered, with the prep mesh populated: `MISSING_REGISTERED_IOS`, `mesh_from_model_node` never called, prep node never extracted
  - (B) auto pose branch with FDI `None`: esthetic forced, no manual-axis disclosure
  - (B2) auto branch where the IOS has a parent transform but no registration key: `MISSING_REGISTERED_IOS`
  - (C) a secret-bearing exception during extraction gives a zero-echo `QC_UNAVAILABLE` and the node is kept
  - (D) a `__class__`-spoofing graph is not attached
- **Real-bundle sweep:** 25 heuristic sites (vertical axis, synthetic r=2 Ti-base). PASS occurred 0 times. `INDEXING_CLEARANCE_UNVERIFIED` was present on every evaluable site. Max wall time was 1.48 s (lower, 466 789 faces) and 0.59 s (upper, 347 801 faces). On the same sites I compared the preset crop (3.5/6 mm) with a wide crop (8/15 mm). Where both evaluated, they never disagreed: the preset `NO_GINGIVAL_SURFACE_OVERLAP` was never followed by an overlapping wide-crop result. So the overlap reason is not a crop artifact on these samples. The wider crop mostly hit the raw IOS's own `SELF_INTERSECTING_SURFACE` / `PINCHED` defects.

## 5. Findings

| Sev | ID | file:line | Finding |
|---|---|---|---|
| P2 | F-1 | `custom_abutment_step.py:1489-1497`, `:1649-1650` | **Usability: the QC is often unavailable on real IOS.** In my sweep, 9 of 25 heuristic sites returned `QC_UNAVAILABLE` (7 of 16 on `real_upper`). Causes were `PINCHED_NON_MANIFOLD_VERTEX` from the crop and `SELF_INTERSECTING_SURFACE` in the raw scan. This is the fail-closed behaviour 198-5 asks for, so it is safe, but the clinician gets no hint why. Follow-up: a distinct Vietnamese sub-reason (e.g. "bề mặt IOS lỗi topo trong vùng") and/or a VTK-side clean step under a separate WP. |
| P2 | F-2 | `custom_abutment_step.py:1577-1581` | **The manual-axis radius may come from the wrong part of the Ti-base.** The radius is the max radial extent within the bottom `max(0.25 mm, 15 %)` of the mesh. If a real Ti-base STL includes the engaging hex or connection below the platform flange, this band captures the narrower hex and underestimates the platform radius. That shifts the analytic cuff ring inward. It is disclosed (`tâm platform theo trục chọn tay`, `kích thước Ti-base minh họa`) and the result can never PASS (198-4), so it is not a blocker. Validate on a vendor Ti-base STL. |
| P3 | F-3 | `custom_abutment_step.py:1586-1589` | `chimney_radius_mm` is set to half the screw-channel diameter whenever the channel is enabled. That conflates the crown access hole with the Ti-base chimney. Upstream only validates the field and does not use it in any metric (`ivn/custom_abutment_qc.py:637,770`), so there is no effect on the verdict. Cosmetic. |
| P3 | F-4 | `test_v2_198:1109-1141` | 198-5 asked to *record* status, reasons, ROI face count and wall time. The test asserts bounds (`<len/5`, `<5 s`) but does not print or persist the values for the DONE evidence. |
| P3 | F-5 | `prosthetic_panel.py:913-927` | The QC runs synchronously on the UI thread after the crown build (≤1.5 s measured on the real meshes). This is acceptable for now; consider the existing worker if the IOS gets denser. |
| P3 | F-6 | n/a (outside the 4 files) | I saw no `REAL_CASES:` evidence from running `ProstheticPanel._on_tibase` end-to-end in PythonSlicer on the real bundles, and no DONE mailbox. The real-bundle tests drive the adapter with a synthetic Ti-base and a heuristic platform. The Lead should confirm the `check_wp_gate.py` evidence before merge. |

## 6. Pass/fail reasoning

None of the 7 clinical overrides is violated. Every fail-closed path I probed preserves `_tibase_node`, gives a zero-echo `UNKNOWN (QC_UNAVAILABLE)` and never PASS. The engaging-indexing honesty invariant holds on both real bundles and on 25 extra sites. The diff stays within the 4 files, with lines 1–865, `tests/contracts/` and the protected panel methods all untouched. The F06 and `/` bans hold on every emitted string. The open items are usability (F-1), an accuracy risk in the disclosed manual-axis branch (F-2) and evidence or cosmetic points; none of them is P0 or P1. **VERDICT: PASS.**

Targeted rerun (`-o addopts="" -q tests/test_v2_198_wire_custom_abutment_qc.py`, with the real-bundle env vars set): **33 passed in 17.23 s**, 0 skipped. `import ivn` resolves to `AUDIT-WAVE25-198/ivn/__init__.py`.
