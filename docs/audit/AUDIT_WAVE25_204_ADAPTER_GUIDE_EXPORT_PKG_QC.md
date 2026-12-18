# AUDIT — Wave 25 Slice 7 `#204 ADAPTER-GUIDE-EXPORT-PKG-QC` (Step 5, independent cross-ecosystem)

- **R2 audited SHA (current):** `a5496b4c`, rebased onto `main @ 90d4245e`, implementing the Lead-approved Option (a) for P1-1.
- **R1 audited SHA:** `8109dcd1` (branch `team/WAVE25-ADAPTER-GUIDE-PKG`, base `main @ ff86e5dd`)
- **Base `main` SHA (R2):** `90d4245e`
- **Auditor:** Claude Opus 5.5 High · gpro2 Claude pool
- **Date:** 2026-12-19 (R1 02:09, R2 02:25 +07)
- **Mode:** read-only code audit + targeted runtime probes. No code or tests were modified, and nothing was committed. This report is the only file written.

## VERDICT (R2 @ `a5496b4c`): PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 3**

- P1-1 is **RESOLVED** in R2 (see the R2 delta section at the end).
- P3-1 and P3-2 carry over from R1. P3-3 is new and informational.

### R1 verdict (superseded): FAIL

R1 @ `8109dcd1` tally: P0: 0 | P1: 1 | P2: 0 | P3: 2

All Opus Step-2 overrides (`204-1..204-5`, `X-1`, `X-2`, Trim 3) are implemented as written and were checked independently (61 probes, 60 passed; the one miss is P3-1 below).

The slice fails on one emergent integration defect (P1-1). With the guide geometry the production pose path actually builds (BSR stepped seat), the adapter always reports `FAIL · SLEEVE_BORE_MISSING_OR_OBSTRUCTED · khớp 0 trên 1 ống`, on both profiles. That clinical claim is false. The implementer saw this behaviour and locked it into a test as "not an adapter bug", but it is not disclosed in the status text or the bundle.

---

## Findings

### P1-1 — Every production stepped-seat guide gets a false "bore obstructed" FAIL on both profiles (not disclosed)
- **Where:**
  - `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py:1720-1731`: the stepped seat maps to slab `[shoulder+trim, h−trim]` with `expected_bore_r = 0.5·seat_d`.
  - `tests/test_v2_204_adapter_guide_export_pkg_qc.py:653-684`: this test asserts the FAIL as the expected outcome.
- **Root cause:** the frozen V2-156 engine runs an *extended through-cylinder* clearance check (`ivn/guide_export_package_qc.py:3087-3131`):
  - It requires a radius of `min(r_min, exp_r − max_bore_err) − tol` to be clear along the whole continuous bore, beyond entry and exit.
  - In a stepped bore, the narrower drill channel below the shoulder breaks that requirement whenever `0.5·channel_d < 0.5·seat_d − max_bore_radius_error_mm`.
- **Why it hits the main path:**
  - `ivn/guide_pipeline.py:2702-2705` (`sleeve_input_for_pose`, the arbitrary-pose path) and `:2914` always build `seat_spec_bsr(...)`.
  - Defaults (`guide_pipeline.py:1575-1576`): `sleeve_seat_mm=5.0`, `sleeve_channel_mm=3.0`, `seat_shoulder_mm=3.0`.
  - Observed BSR preset values: `g=0.2`, `lip=0.5`.
  - Result: seat diameter = 6.2 (r = 3.1) and channel diameter = 3.2 (r = 1.6).
  - The check therefore fails for both profiles: 1.6 < 3.1 − 0.35 = 2.75 (export) and 1.6 < 3.1 − 0.75 = 2.35 (preview).
- **Reproduced** (synthetic phantom with the same production numbers: 6.2/3.2, shoulder 3.5, h 8.0, gap 0.2), output for both `export` and `preview`:
  ```
  FAIL ('SLEEVE_BORE_MISSING_OR_OBSTRUCTED',) max_err=None
  ... Lỗ ống dẫn BOM: khớp 0 trên 1 ống · Sai số bán kính lỗ tối đa: — · Lý do: SLEEVE_BORE_MISSING_OR_OBSTRUCTED
  ```
- **Impact:**
  - The 3.2 mm channel does not obstruct a drill of ≤ 3.0 mm, and the metal sleeve stops at the shoulder. So "bore missing/obstructed" and "0 of 1 sleeves matched" are factually wrong.
  - This happens on 100% of guides from the production pose path, so the chairside QC carries no information there and misleads with a specific defect claim. That conflicts with AGENTS §2 rule 5 (CAD layer must stay runnable, with honest `ESTIMATED` labelling) and rule 1 (real-case usefulness).
  - It errs on the safe side (no false PASS), which is why it is P1 and not P0.
- **Context:** this does **not** violate Opus `204-3`, whose radius mapping is correct. It is an interaction with the frozen engine that the review did not anticipate. The implementer found it, documented it only in a test comment, and neither escalated it nor disclosed it.
- **Required fix (adapter-scoped, pick one; Lead/Opus to decide):**
  - **(a)** For a stepped seat where `0.5·channel_d < 0.5·seat_d − thr(profile)`, keep the engine result in the bundle but have the adapter downgrade the displayed verdict to `UNKNOWN`:
    - add an adapter reason, e.g. `STEPPED_SEAT_ENGINE_UNSUPPORTED`;
    - add a line-3 Vietnamese disclosure: "máng hốc bậc thang: engine V2-156 chỉ mô hình lỗ trụ đơn".
  - **(b)** Add a second BOM evaluation over the channel slab with `0.5·channel_d`. `guide_body.py:1349-1364` also carves the channel exactly at `rc`. Report both.
  - Either way, update `test_v2_204:653-684` so it stops asserting the misleading FAIL as the expected chairside outcome.
  - Confirm on `real_lower`/`real_upper` in the Lead's PythonSlicer 4-profile probe, which should reproduce this.

### P3-1 — A date-shaped `sleeve_ref` passes `_guard_id` (inherited guard policy)
- **Where:** `guide_export_package_step.py:1595-1599` (uses `_guard_id` at `:216-229`, which wraps the shared `validate_clean_identifier`).
- **What happens:** `sleeve_sources[0].sleeve_ref = "1980-02-03"` is accepted as the BOM `catalog_ref`.
- **Why only P3:**
  - It never reaches the status prose, but it does enter `sleeve_bom` and the manifest digest.
  - The source is `catalog_review.sleeves[i].ref`, which is trusted catalog data.
  - `case_tag` behaves the same way.
- **Action:** none for this slice. Consider rejecting date-shaped tokens in the shared guard in Wave 26.

### P3-2 — `204-2` runtime deepcopy self-check is not in the adapter (test-only)
- **Where:** `guide_export_package_step.py:1605-1816`.
- **Opus wording:** "`copy.deepcopy(result.metadata)` at entry. Assert the deep-equality is unchanged at exit."
- **What was done:** the equality check exists only in `test_v2_204:854-877`.
- **Why it is safe:** the adapter is read-only by construction:
  - It uses only `.get` and indexing.
  - Every value is coerced to built-in `float` or `tuple` before reaching the core, so no `md` sub-object is aliased into the engine.
  - My probe confirmed deep-equality, unchanged sha256 of `metadata.json` and STL, unchanged `vertices`/`faces` bytes, and **zero** write-mode `open`/`os.open` calls.
- **Action:** optional hardening only.

---

## Checklist verification

| # | Item | Result |
|---|---|---|
| 1 | `git rev-parse --short HEAD` = `8109dcd1` | PASS |
| 1 | `git diff --stat ff86e5dd..HEAD` touches exactly 3 files (+2100 lines, 0 deletions) | PASS |
| 1 | `guide_export_package_step.py` lines 1–989 untouched (single hunk `@@ -987,3 +987,949`, 0 `-` lines) | PASS |
| 1 | `tests/contracts/` untouched | PASS |
| 1 | Banned `"ce"+"ph"+"vn"` token: 0 hits in all 3 files | PASS |
| 1 | `import re` kept (`:25`); 0 new `re.compile` (diff grep = 0; AST count = 1, the pre-existing `_HEX64_RE` at `:126`) | PASS |
| 1 | Py3.9 AST parse, `from __future__ import annotations`, standalone `spec_from_file_location` load | PASS |
| 204-1 | Resolution order: caller `catalog_refs[i]` (`:1587`) → `sleeve_sources[i]["sleeve_ref"]` via `_guard_id` (`:1590-1599`) → `UNSPECIFIED-SLEEVE` (`:1601-1602`) | PASS |
| 204-1 | `has_unspecified_sleeve_ref` and `catalog_ref_sources` in the bundle (`:1801-1814`); Vietnamese disclosure in line 3 (`:1908-1909`) | PASS |
| 204-1 | Never reads `s_md["catalog_ref"]` (a bogus key planted in the probe is ignored) | PASS |
| 204-1 | Dimensions read from `s_md["sleeve"]` (`:1701-1707`) | PASS |
| 204-2 | Metadata deep-equal; sha256 of `metadata.json` and STL unchanged; mesh bytes unchanged; 0 write opens | PASS (see P3-2) |
| 204-3 | Seat radius = `0.5·seat_d` with no gap added (`:1731`, probe = 3.1) | PASS |
| 204-3 | Plain bore radius = `0.5·_BORE_DIAMETER_MM(inner, gap)` (`:1736`, probe = 1.6) | PASS |
| 204-3 | Cross-check of `guide.seats[i]` against `gp["seats"][i]`, including None vs dict (`:1534-1571`) | PASS |
| 204-3 | Slab validity (`:1740-1752`): `z0≥0`, `z1≤h`, `slab≥min`; shoulder > h raises `SHOULDER_OUTSIDE_SLEEVE_HEIGHT` (`:1723`) for both opening sides; shoulder = h (coronal) and shoulder = 0 (apical) raise `INVALID_SLEEVE_EVAL_SLAB` | PASS |
| 204-3 | `sleeve_height == z1−z0 == ‖exit−entry‖` (7.31 vs 7.31); vectors are tuples of built-in `float` | PASS |
| 204-4 | `preview_only is True` → preview; `False` → export; missing key → export; non-bool → `INVALID_PREVIEW_ONLY_FLAG` (`:1648-1651`) | PASS |
| 204-5 | `_EVAL_EXPORT_PKG_QC`, `_JSON_LOADS`, `_BORE_DIAMETER_MM` bound at load (`:1015-1017`); post-import monkeypatching of `json.loads`, `ivn.guide_body.bore_diameter_mm` and the core evaluator has no effect | PASS |
| Trim 3 | No manifest hex in the prose (64-hex, 12-hex, 8-hex prefixes and any `[0-9a-f]{12,}` run checked); `manifest_sha256` kept in the bundle (`:1808`) | PASS |
| X-1 | `parents[4]` (`:1030`) | PASS |
| X-1 | Lexical and absolute parent-chain symlink/junction walk; darwin `/var`, `/tmp`, `/etc` exempt (`:1212-1258`) | PASS |
| X-1 | `O_NOFOLLOW`, `fstat` regular file, ≤ 65536 bytes, bounded read, `(st_dev, st_ino)` checks for the lexical, resolved and fd paths (`:1261-1331`) | PASS |
| X-1 | Path type handling: `bytes` PathLike and raw `bytes` → static `INVALID_PRESET_PATH` (`:1387-1398`) | PASS |
| X-1 | NaN/Infinity and duplicate keys rejected; exact key sets; `printer_calibration_verified is False`; bool-as-int rejected; invalid UTF-8 rejected; every error message is static (no path echoed) | PASS |
| X-2 | `disclaimer_vi` and every status line pass `validate_clean_identifier` (`:1194-1209`, `:1912-1923`) | PASS |
| X-2 | Sweep of 54 lines (2 profiles × 2 unspec × 2 carved × PASS/FAIL with all 10 reasons, plus max_err None, plus UNKNOWN, plus disclaimer): 0 `/`, 0 `\`, 0 F06 tokens (`cort`, `density`, `mineral`, `bmd`, `calibrated`, `mật độ`, `hounsfield`, `misch`, `lekholm`, `zarb`, `\bHU\b`, `\bGV\b`, `\bD[1-5]\b`); count shown as `khớp X trên Y ống` | PASS |
| X | `ReviewGraph`: exact `type(...) is` check (`:149` via `:1623`); subclass and `object()` rejected; graph unchanged after use | PASS |

## Adversarial verification log

- **Environment:**
  - venv: `../../implantvn/.venv` (Python 3.14.6).
  - `import ivn` resolves to `…/AUDIT-WAVE25-204/ivn/__init__.py`, i.e. this worktree.
  - `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` were set to `…/implantvn/outputs/demo_bundles`.
- **Targeted pytest:** `pytest -q tests/test_v2_204_adapter_guide_export_pkg_qc.py tests/test_v2_156_guide_export_package_and_bom_qc.py` gave **138 passed in 105.81s**.
- **Independent probe script:** kept in the session scratch folder, outside the repo. **61 checks, 60 PASS.** The single FAIL is P3-1 (date-shaped ref accepted). Highlights:
  - **204-1 fallbacks:** no `sleeve_sources` key, length mismatch, non-dict entry, int ref, blank ref and PHI ref all resolve to `UNSPECIFIED-SLEEVE` plus a line-3 disclosure, with no echo of the bad value.
  - **204-3:** shoulder 8.0001 > h=8.0 fails closed for both opening sides; boundary shoulders fail closed; a None seat object paired with a metadata seat is rejected as a mismatch.
  - **Loader:** symlinked parent directory (absolute and relative), symlinked leaf, a directory, a 65537-byte file, a `bytes` PathLike, raw `bytes`, NaN/Infinity, duplicate key, calibration flag set to true, missing or extra keys, a slash, `HU` or `density` in the disclaimer, a `bsr_observed` source and bad UTF-8 are all rejected, each with a static code and no path echoed.
  - **TOCTOU:** an inode swapped between `lstat` and `os.open` is rejected with `INVALID_FILE_DESCRIPTOR`.
- **P1-1 reproduction:** the production BSR stepped-seat geometry (6.2/3.2 mm) gives `FAIL · SLEEVE_BORE_MISSING_OR_OBSTRUCTED · khớp 0 trên 1 ống` on both the `export` and `preview` profiles.
- **Verification level:** synthetic phantoms only. Real `real_lower`/`real_upper` PythonSlicer calibration is left to the Lead's separate probe, as scoped; it is expected to confirm P1-1.

## R1 pass/fail reasoning (superseded by R2)

- **Overrides:** every mandated override (`204-1..5`, Trim 3, `X-1`, `X-2`), diff hygiene, the PHI/F06 guards and the read-only guarantees are implemented correctly and survived adversarial probing.
- **The blocker:** the slice still fails because of P1-1. On the geometry the production pose pipeline always builds, the adapter's chairside output is deterministically wrong: it shows a specific false defect claim, not `UNKNOWN`. The developer knew about it, and it is not disclosed.
- **Fix size:** small and adapter-scoped (option (a) or (b) above), plus updating `test_v2_204:653-684`. Once that is in, a re-audit should only need the P1-1 delta and a re-run of this probe set.

---

## R2 delta re-audit @ `a5496b4c` (Option (a))

### Scope and hygiene
- **SHA:** `git rev-parse --short HEAD` = `a5496b4c`.
- **Diff vs base:** `git diff --stat 90d4245e..HEAD` touches only the 3 allowed files (+2334 lines, 0 deletions).
- **R2 commit only:** `git diff --stat HEAD~1..HEAD` touches `guide_export_package_step.py` (+129/−17) and `test_v2_204` (+126/−4).
- **Lines 1–989 untouched:** the single slicer hunk is `@@ -987,3 +987,1061`, with 0 `-` lines against `90d4245e`.
- **Other checks:**
  - `tests/contracts/` untouched.
  - Banned `"ce"+"ph"+"vn"` token: 0 hits in all 3 files.
  - AST `re.compile` count: 1 in logic (the pre-existing `_HEX64_RE`), 0 in the test.
  - Py3.9 AST parse clean for both `.py` files.

### What changed
- **New constants:** `_ADAPTER_REASON_STEPPED_SEAT = "STEPPED_SEAT_ENGINE_UNSUPPORTED"` plus allow-sets for adapter reasons, effective reasons and effective statuses (`guide_export_package_step.py:1083-1086`).
- **Per-sleeve flag:** `is_stepped_unsupported` is set when `0.5·channel_d < 0.5·seat_d − thresholds.max_bore_radius_error_mm` (`:1738-1743`). This is the same envelope the frozen engine checks at `ivn/guide_export_package_qc.py:3087-3131`, and it uses the threshold of the selected profile.
- **Verdict helper `_compute_effective_export_pkg_verdict`** (`:1849-1874`). The raw `qc` and `diagnostics` are kept untouched. The overall status is set as follows:

  | Raw engine result | Overall status | Effective reasons |
  |---|---|---|
  | No stepped flag | raw status | raw reasons |
  | Stepped + raw FAIL + a *non-stepped* sleeve obstructed | `FAIL` | all raw reasons + `STEPPED_SEAT_ENGINE_UNSUPPORTED` |
  | Stepped + raw FAIL with only `SLEEVE_BORE_MISSING_OR_OBSTRUCTED` | `UNKNOWN` | `STEPPED_SEAT_ENGINE_UNSUPPORTED` |
  | Stepped + raw FAIL with other (non-bore) reasons | `FAIL` | the non-bore reasons + `STEPPED_SEAT_ENGINE_UNSUPPORTED` |
  | Stepped + raw PASS | `UNKNOWN` | `STEPPED_SEAT_ENGINE_UNSUPPORTED` |

- **Formatter:**
  - It recomputes the effective verdict from `diagnostics.per_sleeve` plus the flags, and returns the static `UNKNOWN (QC_UNAVAILABLE)` line on any mismatch.
  - On a stepped seat with no other obstruction, line 2 reads "chưa đánh giá được trên lỗ bậc thang (N ống)". The misleading "khớp 0 trên N" and the radius error are not shown.
  - Line 3 adds the disclosure "máng hốc bậc thang: engine V2-156 chỉ mô hình lỗ trụ đơn nên không đánh giá lỗ bậc thang (dùng QC khít ống dẫn V2-107)".

### Adversarial verification (R2)
- **Targeted pytest:** `pytest -o addopts="" -q tests/test_v2_204_adapter_guide_export_pkg_qc.py`, with `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` set to `…/implantvn/outputs/demo_bundles`, gave **31 passed in 11.13s**.
- **Independent R2 probe script** (session scratch folder): **27 of 27 checks PASS**, plus 1 separate inline probe:

| Probe | Result |
|---|---|
| BSR stepped seat 6.2/3.2 mm, shoulder 3.5, gap 0.2, **export** | `overall_status=UNKNOWN`, effective reasons `(STEPPED_SEAT_ENGINE_UNSUPPORTED,)`; raw `qc.status` stays `FAIL` (raw object untouched); line 1 `]: UNKNOWN`; no `SLEEVE_BORE_MISSING_OR_OBSTRUCTED` and no "khớp 0 trên 1" in the text |
| Same, **preview** | Identical result: `UNKNOWN` + `STEPPED_SEAT_ENGINE_UNSUPPORTED` |
| Line-3 Vietnamese disclosure (both profiles) | Present; every line passes `validate_clean_identifier`; 0 `/`, 0 `\`, 0 F06 tokens (`cort`, `density`, `mineral`, `bmd`, `calibrated`, `mật độ`, `hounsfield`, `misch`, `lekholm`, `zarb`, `\bHU\b`, `\bGV\b`, `\bD[1-5]\b`), no `[0-9a-f]{12,}` hex run |
| Mixed: stepped sleeve + plain sleeve **genuinely obstructed** (a separate closed solid inside the plain bore), export and preview | **FAIL** on both; `per_sleeve` open = `[False, False]`; effective reasons keep `SLEEVE_BORE_MISSING_OR_OBSTRUCTED` + `STEPPED_SEAT_ENGINE_UNSUPPORTED`; line 2 shows "khớp 0 trên 2 ống" |
| Mixed: stepped sleeve + plain bore that is too narrow (r_in 0.3 or 1.0) | **FAIL** with `SLEEVE_BORE_RADIUS_MISMATCH` |
| Stepped seat + embossed label character height 1.0 mm | **FAIL** (`EMBOSS_CHARACTER_TOO_SMALL`) |
| Stepped seat + volume out of range (preset `min_mesh_volume_mm3=79000`) | **FAIL** (`MESH_VOLUME_OUT_OF_RANGE`) |
| Stepped seat + bounding box exceeded (preset `max_bbox_extent_mm=5`) | **FAIL** (`BOUNDING_BOX_EXCEEDED`) |
| Stepped seat + open mesh (one face dropped) | **FAIL** (`MESH_TOPOLOGY_INVALID`) |
| Plain bore only | `PASS`, unchanged, `adapter_reasons=()` |
| Non-intruding stepped seat (6.2/5.7, gap 0.8) | `PASS`, not flagged |
| Formatter tampering, 13 variants (PASS or FAIL forged over UNKNOWN, adapter reason dropped, flags as list, flag-length mismatch, `has_stepped` False while flags True, unknown adapter reason, injected effective reason, bogus status string, non-bool `bore_open`, empty `per_sleeve`, missing `overall_status`, int flag in place of bool) | All return the static `UNKNOWN (QC_UNAVAILABLE)` line, with nothing echoed |

### R2 findings
- **P1-1: RESOLVED.**
  - BSR stepped-seat guides now show an honest `UNKNOWN` with the adapter reason and a disclosure, on both profiles.
  - Real non-bore defects and genuinely obstructed non-stepped bores still `FAIL`.
  - No path leads to a false `PASS`: a stepped flag can only lower a PASS to `UNKNOWN`, never raise it.
- **P3-3 (new, informational):**
  - The formatter's consistency check rebuilds the verdict from `diagnostics` plus the stepped flags carried in the bundle. It cannot re-derive those flags from geometry, because seats are not in the bundle. So someone who forges *all* of `stepped_seat_engine_unsupported_sleeves`, `has_stepped…`, `overall_status`, `adapter_reasons` and `effective_failure_reasons` consistently could turn a FAIL caused only by obstruction into `UNKNOWN`. They could never turn it into `PASS`.
  - Separately, a real obstruction inside a flagged stepped seat is also shown as `UNKNOWN` (with the V2-107 pointer), not `FAIL`.
  - Both behaviours err on the safe side and the bundle is produced in-process. No action is needed for this slice. Wave 26 could have the adapter seal the bundle (e.g. an HMAC or an id-bound flag digest) if bundles start crossing process boundaries.
- **P3-1 and P3-2:** unchanged from R1, still informational.

### R2 pass/fail reasoning
- **Tally:** 0 P0 and 0 P1.
- **Option (a):** implemented as approved, with correct engine-envelope parity, profile-aware thresholds, honest disclosure that passes the PHI/F06 guard, and formatter checks that resist tampering.
- **R1 guarantees:** all re-confirmed by the passing targeted suite (diff hygiene, `204-1..5`, `X-1`, `X-2`, Trim 3).
- **Verification level:** synthetic phantoms only. `real_lower`/`real_upper` PythonSlicer confirmation stays with the Lead's 4-profile probe, which should now show `UNKNOWN · STEPPED_SEAT_ENGINE_UNSUPPORTED` instead of the R1 false FAIL.

**VERDICT (R2 @ `a5496b4c`): PASS.** P0: 0 | P1: 0 | P2: 0 | P3: 3.
