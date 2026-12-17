# AUDIT-V2134 — Opposite-Model Adversarial Audit of `V2-134` (`ivn/nav_export.py`, `ivn/multi_implant.py`)

- **VERDICT:** `FAIL`
- **Audited Commit SHA:** `d8f2afb` (`d8f2afbfcce7b555df44cfe2249e94079fabb966`)
- **Main Base SHA:** `db46219` (branch `team/AUDIT-V2134`; `d8f2afb` parent `bcc5efe`; clean `git merge-tree --write-tree main HEAD` -> `21c5e3f21e5e1a2387efb360b9d796f6a37d01c7`)
- **Finding Counts:** `P0: 0 | P1: 2 | P2: 3 | P3: 1`
- **Auditor:** Independent opposite-model adversarial review (`Carbon High` auditing `Neon Extra`'s `V2-134 @ d8f2afb`)

---

## 1. Scope & Verification Summary

- **Commit diff scope (`git show --name-only --pretty="" d8f2afb`):** Strictly 4 files (`ivn/nav_export.py`, `ivn/multi_implant.py`, `tests/test_v2_134_nav_export_and_multi_implant_astra_hotfix.py`, `outputs/agent_mailbox/to_claude/V2-134_DONE.md`). `0` edits in `tests/contracts/`.
- **Static & compatibility gates:**
  - `scripts/check_portability.py`: `OK: 0 portability violations found.`
  - `scripts/check_windows_readiness.py ivn slicer scripts`: `270 files, 0 findings (advisory)`
  - Python 3.9 AST parse: `AST_39_OK 3` (verified both via `feature_version=(3, 9)` and natively in `PythonSlicer 3.9.10`)
  - Legacy branding check: `ZERO_LEGACY_BRAND_OK 4`
- **Dual-runtime execution (all runs wrapped via `resource_guard.py --kind python --wait`, `ivn.__file__` asserted inside `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2134/ivn`, no Slicer GUI):**
  - **`.venv` Python 3.14.6 / NumPy 2.5.5:** `pytest -q -n 1 --tb=short -p no:cacheprovider` across `test_v2_134`, `test_nav_export`, `test_multi_implant`, `test_v2_93`, `test_v2_95`, `test_v2_101` -> **`403 passed in 28.14s`**, plus full independent adversarial probe suite.
  - **Headless `PythonSlicer 3.9.10` / NumPy 1.26.4:** Reproduced 100% of findings below identically AND verified `real_lower` (`(450, 550, 550)`, `rt=True`, `gap=4.0 mm`, `PASS_STRAIGHT`) and `real_upper` (`(262, 394, 394)`, `rt=True`, `gap=4.0 mm`, `PASS_STRAIGHT`) via `ImplantVNLib.logic.real_sample.get_real_bundle(...)` (`IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`).

---

## 2. Status of Original `XA-CORE-GEO4` Findings (`P1-1..P1-6`, `P2-1`)

| Original ID | Module | Verdict | Notes |
|---|---|---|---|
| `P1-1` | `ivn/nav_export.py` | **CLOSED** | `xnav_roundtrip_report` rejects `"cm"`, `"MM"`, `None`, `EvilStr("mm")`, `1`, `"m"`; catches `180°`, `0.5°`, `1e-4°`, `2e-6°` axial roll flips; `SE(3) +1000 mm` errs `<= 1.14e-13 mm`, `0.0 deg`. |
| `P1-2` | `ivn/nav_export.py` | **INCOMPLETE (`P1-1`, `P1-2` below)** | Original 9 Astra strings blocked & 6 clean ASCII IDs pass, but live probes broke `provenance["generator"]`, `gpi_dumps` `marker_ids`, post-construction dict mutations, 15 DICOM/F06 payloads, AND falsely blocked `"Hàm dưới: răng 46"`. |
| `P1-3` | `ivn/nav_export.py` | **CLOSED** *(sibling `P2-1`)* | `validate_se3` & `NavTolerances` reject `NaN`/`Inf`/`bool`/negative/`>max`, reflection `diag(-1,1,1,1)`, scaling `1.0001`, perspective `1e-8`; `1e200` angle/matrix finite (`63.434949°`); `1e308` apex overflow rejected. |
| `P1-4` | `ivn/multi_implant.py` | **CLOSED** | Buried implant inside closed tooth box + stray open triangle (`compatible=False, adj=(0.0,)`), vertex-pinched open triangle, inverted closed component, and non-manifold edge all handled fail-closed. |
| `P1-5` | `ivn/multi_implant.py` | **CLOSED** | Cross-site `(implant_i, sleeve_j)` collision (`compatible=False, min_clearance_mm=0.0, depth=2.0 mm`) & clearance (`0.4 < 1.0`) caught. |
| `P1-6` | `ivn/multi_implant.py` | **CLOSED** *(sibling `P2-2`)* | `15/15` random `SE(3) ±1000 mm` exact boundary poses pass in `check_implant_pairs` & parallelism; skew cylinders & tapered frustums at `2-1e-11` and `1e-6-1e-11` never false-pass; strict `type(...) is bool` enforced on `undirected_axes`/`undirected`. |
| `P2-1` | `ivn/multi_implant.py` | **MOSTLY CLOSED** *(sibling `P2-3`)* | `PairCheckResult` / `GuidePair` / `CommonPathCheck` block `passed=True` / `violations=()` forgeries; converging-apex & staggered-shaft 3D body collisions fail with `has_collision=True`, including inside `MultiImplantParallelismReport.validate()`. |

---

## 3. Blocking Findings (`P1`: 2)

### `P1-1` (`ivn/nav_export.py:512-537, 667-674, 731, 752`) — Unvalidated `provenance["generator"]`, `gpi_dumps` `marker_ids`, and Post-Construction Dict Mutations Leak PHI/F06 Verbatim into Navigation Exports

- **Root Cause:**
  1. `_check_plan` (`lines 529-536`) validates `source`, `created_utc`, and `generator_version`, but **never validates `provenance["generator"]`** (nor does `loads` at `line 674`, which only calls `_str`) and **never checks `set(plan.provenance) == _PROV_KEYS`**.
  2. `_check_implant` (`lines 373-423`) never re-validates `im.drill` or `im.sleeve` keys/values via `_opt_dict` (only checks `outer > inner` on `im.sleeve`).
  3. `_gpi_frame` (`line 731`) and `_gpi_markers` (`line 752`) validate `marker_ids` / `markers[*]["id"]` with plain `_str(...)` instead of `_validate_clean_nav_str(...)`.
- **Dual-Runtime Reproducer (`.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  ```python
  pl = ne.make_plan(img, [im], source="SITE_LOWER_46")
  pl.provenance["generator"] = "PatientID=DEMO"
  assert "PatientID=DEMO" in ne.dumps(pl)                     # LEAKED verbatim into JSON + accepted by loads()
  pl2 = ne.make_plan(img, [im], source="SITE_LOWER_46")
  pl2.provenance["patient_name"] = "Nguyen Van A"
  ne.xnav_export_dict(pl2, image_position=(0, 0, 0))          # ACCEPTED (also navident_research_dict)
  pl3 = ne.make_plan(img, [dataclasses.replace(im, drill={"diameter_mm": float("nan"), "PatientID": "DEMO"})])
  ne.xnav_export_dict(pl3, image_position=(0, 0, 0))          # ACCEPTED with NaN & PHI key in drill
  gpi = ne.gpi_dumps(plan, frame={..., "marker_ids": ["PatientID=DEMO", "(0010,0010)", "650 HU"]}, markers=[...])
  assert "PatientID=DEMO" in gpi and "(0010,0010)" in gpi and "650 HU" in gpi  # LEAKED verbatim into GPI JSON
  ```
- **Required Fix:**
  - In `_check_plan`: require `type(plan.provenance) is dict and set(plan.provenance) == _PROV_KEYS`, and validate `plan.provenance["generator"]` through `_validate_clean_nav_str(..., "generator")` (zero echo).
  - In `_check_implant`: re-validate `im.drill` and `im.sleeve` via `_opt_dict` so post-construction dict mutations (`NaN`, extra PHI keys) cannot pass `xnav_export_dict` or `navident_research_dict`.
  - In `_gpi_frame` and `_gpi_markers`: validate every marker ID with `_validate_clean_nav_str(..., "marker_id")`.

### `P1-2` (`ivn/nav_export.py:235-249, 279-313`) — `_validate_clean_nav_str` Misses 8-Hex/Group-0020/0040 DICOM Tags & F06 Separator/IPA/Vietnamese Variants (`phi_free=True`), While ASCII `_NAV_WIN_DRIVE_RE` Falsely Rejects Clean Vietnamese Clinical Labels

- **Root Cause:**
  1. `_NAV_RAW_DICOM_GROUP_TAG_RE` (`line 235`) only matches parenthesized `(0008|0010,xxxx)`, missing 8-hex DICOM tags (`00100010`, `00100020`), unparenthesized `0010,0010`, and standard DICOM UID/workflow groups `(0020,000D)` (StudyInstanceUID), `(0020,000E)` (SeriesInstanceUID), `(0040,1001)` (RequestedProcedureID).
  2. `_NAV_EXTRA_F06_RE` (`lines 244-248`) and `ivn/phi_f06_guard.py` miss non-standard separators between `H`/`U` and `G`/`V` (`H=U`, `H+U`, `H*U`, `H⋅U` U+22C5, `H·U` U+00B7, `G=V`), IPA small-cap `"ʜᴜ"` (U+029C + U+1D1C — U+1D1C has `"LATIN"` in its Unicode name so non-Latin script check passes), and Vietnamese gray-value / density phrases `"giá trị xám"` / `"gia_tri_xam"` / `"đậm độ xương"`.
  3. `_NAV_WIN_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:")` (`line 249`) uses an ASCII-only lookbehind instead of Unicode `\w` + path separator (`[/\\]`). In `"Hàm dưới: răng 46"`, `'i'` is preceded by `'ớ'` (U+1EDB, not in `[A-Za-z0-9_]`), so `i:` falsely triggers `_NAV_WIN_DRIVE_RE` even though canonical `ivn.phi_f06_guard.validate_clean_identifier("Hàm dưới: răng 46", ascii_only=False)` accepts it! `"Site A: tooth 46"` is likewise falsely rejected via `A:`.
- **Dual-Runtime Reproducer (`.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  - **10/10 ASCII bypasses (`status='PASS', phi_free=True` in `verify_nav_fiducial_lever_arm_tre` & accepted in `make_plan`):** `"00100010"`, `"00100020"`, `"0010,0010"`, `"(0020,000D)"`, `"(0020,000E)"`, `"(0040,1001)"`, `"H=U"`, `"H+U"`, `"H*U"`, `"G=V"`, `"gia_tri_xam"`.
  - **5/5 Unicode/Vietnamese F06 bypasses (accepted in `make_plan(..., source=...)`):** `"H\u22c5U"`, `"H\u00b7U"`, `"\u029c\u1d1c"`, `"giá trị xám"`, `"đậm độ xương"`.
  - **Clean-label false positives:** `make_plan(img, [im], source="Hàm dưới: răng 46")` and `source="Site A: tooth 46"` raise `NavExportError` (while `validate_clean_identifier("Hàm dưới: răng 46", ascii_only=False)` succeeds).
- **Required Fix:**
  - Replace `_NAV_WIN_DRIVE_RE` with a path-aware Unicode-safe drive check `re.compile(r"(?<!\w)[A-Za-z]:[/\\]")` (relying on `phi_f06_guard` for general paths so `"Hàm dưới: răng 46"` and `"Site A: tooth 46"` pass while `"C:\\Users\\..."` and `"D:/scan.dcm"` stay blocked).
  - Extend `_NAV_RAW_DICOM_GROUP_TAG_RE` to cover optional parens + 8-hex tags for DICOM identifier/UID/workflow groups (`0008`, `0010`, `0020`, `0032`, `0038`, `0040`).
  - Extend `_NAV_EXTRA_F06_RE` / folding in `_validate_clean_nav_str` to normalize IPA small-cap lookalikes (`\u1d1c->u`, `\u0262->g`, `\u1d20->v`, etc.), block punctuation-separated `H<sep>U` / `G<sep>V` (`[=+*·⋅:;\s_./-]+`), and block NFD-folded `"gia tri xam"` / `"dam do xuong"` (`"giatrixam"`, `"damdoxuong"`).

---

## 4. Non-Blocking Findings (`P2`: 3, `P3`: 1)

### `P2-1` (`ivn/nav_export.py:911-922`) — `xnav_implant_matrix` Accepts Valid `SE(3)` `matrix_4x4` Whose Z-Axis Contradicts `im.axis_lps`
- **Dual-Runtime Repro:** `im_flipz = dataclasses.replace(im, matrix_4x4=tuple(tuple(r) for r in np.diag([-1.0, 1.0, -1.0, 1.0])))` has `det=+1` (`validate_se3` passes) while its Z-column `(0, 0, -1)` is opposite to `im.axis_lps = (0, 0, +1)` and its translation `(0, 0, 0)` disagrees with `im.platform_lps = (10, 20, 30)`, yet `xnav_implant_matrix(im_flipz, image_position=(0, 0, 0))` returns a 4×4 matrix silently.
- **Fix:** In `_bsp_implant_matrix`, verify `max(|A[:3, 2] - ax|) <= max(tol_f, 1e-9)` and `max(|A[:3, 3] - platform|) <= max(tol_f, 1e-9)` (or keep only orthogonality if caller intentionally supplies `np.eye(4)` with matching `z == axis`, checking `test_p1_3_xnav_implant_matrix_rejects_reflection_and_keeps_valid_se3` line 410 which uses `np.eye(4)` where `z == (0,0,1) == im.axis_lps`).

### `P2-2` (`ivn/multi_implant.py:1398, 1402`) — `check_common_insertion_path` Adjacent-Mesh Clearance Gates Flip Across `SE(3) ±1000 mm` (`7/10` Poses)
- **Dual-Runtime Repro (`.venv 3.14.6` & `PythonSlicer 3.9.10`):** With `s1` (`D=4` at origin), `s2` at `(25, 0, 0)`, closed box `[4, 10] × [-5, 5] × [-2, 12]` (exact implant-to-box gap = `2.0 mm`), and `min_adjacent_clearance_mm=2.0`, origin returns `compatible=True` (`d=1.414213562373095` sleeve-to-box, `imp_min=2.0`), while rotating/translating by 10 random `SE(3) ±1000 mm` transforms (`rng=default_rng(134)`) flips **`7/10` poses** to `compatible=False` (`R45:adjacent_clearance`), because lines 1398 (`imp_min < adj_limit`) and 1402 (`slv_min < sleeve_gap`) omit `- _BOUNDARY_ULP_TOL_MM` (unlike lines 1355 and 1359).
- **Fix:** Apply `- _BOUNDARY_ULP_TOL_MM` consistently at lines 1398 (`imp_min < adj_limit - _BOUNDARY_ULP_TOL_MM`) and 1402 (`slv_min < sleeve_gap - _BOUNDARY_ULP_TOL_MM`), and `+ _BOUNDARY_ULP_TOL_DEG` at line 1335 (`angle > site.max_abutment_angle_deg + _BOUNDARY_ULP_TOL_DEG`).

### `P2-3` (`ivn/multi_implant.py:548-565, 755-778, 795-833`) — Unvalidated `SurfaceDistanceResult` Permits `NaN`/Negative/`(0, False)` Inside `GuidePair` and Mismatched Lengths in `CommonPathCheck`
- **Dual-Runtime Repro (`.venv 3.14.6` & `PythonSlicer 3.9.10`):** `bad_sd = SurfaceDistanceResult(distance_mm=math.nan, overlap=False, penetration_depth_mm=None, penetration_note="")` (and `distance_mm=-5.0`, or `distance_mm=0.0, overlap=False`) is accepted inside `GuidePair(clean_pair, 10.0, 10.0, bad_sd, (), implant_sleeve=bad_sd)`. When wrapped into `CommonPathCheck("lower", (0,0,1), (0.0,), (), (gp_bad,), ())`, `CommonPathCheck.__post_init__` accepts both the mismatched `len(deviations_deg)=1` / empty `drill_depths=()` AND the `NaN` `SurfaceDistanceResult` (whose `NaN` silently drops out of Python `min([6.0, nan, nan]) -> 6.0` in `min_clearance_mm`!).
- **Fix:** Add `__post_init__` to `SurfaceDistanceResult` (exact type, finite `distance_mm >= 0`, strict `bool` `overlap`, `overlap == True => distance_mm == 0.0`, `overlap == False => distance_mm > 0.0 and penetration_depth_mm is None`, valid `exactness`) and enforce `SurfaceDistanceResult.__post_init__` inside `GuidePair.__post_init__`; in `CommonPathCheck.__post_init__`, validate `len(deviations_deg) == len(drill_depths) >= 2` and `len(pairs) == n * (n - 1) // 2` with strict `DrillDepth` element types.

### `P3-1` (`ivn/nav_export.py:1168`) — `xnav_roundtrip_report` Final Threshold Check Relies on `worst[k] > tol` Without Explicit `math.isfinite` Guard
- **Detail:** Line 1158 sets `worst["axis_deg"] = rot_deg` when `not math.isfinite(rot_deg)`, but line 1168 checks `any(worst[k] > tdeg ...)` where `NaN > tdeg` evaluates to `False`. Currently unreachable because `validate_se3` precedes it, but should explicitly check `not math.isfinite(worst[k]) or worst[k] > tol` for fail-closed defense-in-depth.

---

## 5. Verdict & Next Steps

- **VERDICT: `FAIL` (`0 P0 · 2 P1 · 3 P2 · 1 P3`).**
- Block merge of `V2-134 @ d8f2afb` until `V2-134 R2` closes `P1-1` and `P1-2` (and ideally `P2-1`, `P2-2`, `P2-3`, `P3-1` in the same round), followed by targeted re-audit `AUDIT-V2134R`.
