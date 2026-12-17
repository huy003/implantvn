# AUDIT-V2134R — Independent Opposite-Model Adversarial Re-Audit of `V2-134 R2` (`ivn/nav_export.py`, `ivn/multi_implant.py`)

- **VERDICT:** `PASS`
- **Audited Commit SHA:** `f8332fe`
- **Main Base SHA:** `83bbea4`
- **Finding Counts:** `P0: 0 | P1: 0 | P2: 2 | P3: 1`
- **Auditor:** Independent opposite-model adversarial re-audit (`Carbon High` on `gultra2` auditing `V2-134 R2 @ f8332fe` against `main @ 83bbea4`, following `AUDIT_V2134.md @ d8f2afb`)

---

## 1. Scope & Verification Summary

- **Commit diff scope (pre-verified by Lead):** Strictly 4 files (`ivn/nav_export.py`, `ivn/multi_implant.py`, `tests/test_v2_134_nav_export_and_multi_implant_astra_hotfix.py`, `outputs/agent_mailbox/to_claude/V2-134_DONE.md`). `0` edits in `tests/contracts/`.
- **Static & compatibility gates:**
  - `python3 scripts/check_portability.py ivn slicer scripts`: `OK: 0 portability violations found.`
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts`: `Windows readiness: 270 files, 0 findings (advisory)`
  - Python 3.9 AST parse (`ast.parse(..., feature_version=(3, 9))` on `ivn/nav_export.py`, `ivn/multi_implant.py`, `tests/test_v2_134_nav_export_and_multi_implant_astra_hotfix.py`): `AST_39_OK 3`
  - Legacy branding & mailbox gate: `ZERO_LEGACY_BRAND_OK 4 | DONE_LINES=18` (`<= 25` lines)
- **Test & adversarial probe execution (sandbox Python 3.14, `ne.__file__` & `mi.__file__` asserted inside `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2134/ivn`):**
  - Required 6-suite regression run (`test_v2_134_nav_export_and_multi_implant_astra_hotfix.py`, `test_nav_export.py`, `test_multi_implant.py`, `test_v2_93*.py`, `test_v2_95*.py`, `test_v2_101*.py`; minimal import-only `pydicom` shim in external scratch dir so `ivn/geom/dicom_io.py:33` imports inside standalone sandbox Python): **`426 passed, 7 skipped, 0 failed in 27.14s`** (`test_v2_134` alone: `82 passed, 2 skipped` out of `84` items; skipped items are strictly external `IMPLANTVN_DEMO_BUNDLE_DIR` `real_lower`/`real_upper` bundle reads outside CLI sandbox `cwd`, scheduled for immediate `PythonSlicer 3.9.10` verification by Lead).
  - Additional frame/export/guide regression suites (`test_v2_48_nav_export_frames.py`, `test_v2_13*.py`, `test_v2_52*.py`): **`289 passed, 4 skipped, 0 failed in 9.62s`** (combined **`715 passed, 0 failed`**).
  - Independent adversarial probe suite:
    - `40x` random `SE(3) ±1000 mm` roundtrip probes (`seed=20261217`) across `dumps`/`loads` (bit-identical), `xnav_export_dict`, `navident_research_dict`, `xnav_roundtrip_report` (`platform_mm <= 1e-11`, `apex_mm <= 1e-11`, `axis_deg <= 1e-9`), and `verify_nav_fiducial_lever_arm_tre` (`|ΔTRE| <= 1e-11 mm`).
    - `100x` random `SE(3) ±1000 mm` exact-boundary (`2.0 mm`) probes (`seed=134`) + sub-threshold (`2.0 - 1e-7 mm`) probes confirming zero boundary loosening (`G1–G3` preserved) and `0/1400` false-passes across `1e-5..0.5 mm` true overlaps (`seed=99`).
    - Improper reflections (`diag(-1,1,1,1)`, `diag(1,-1,1,1)`, `diag(1,1,-1,1)`, `diag(-1,-1,-1,1)`, Householder `I - 2 u u^T`), `1e-6` scale/shear, `1e-8` perspective row, `1e200` / `1e308` / `10**400` overflow, `1e-320` subnormal underflow, `-0.0`, `EvilStr` / `EvilDict`, dataclass tamper gates, immutable `approval="not_approved"` / `review_status="draft_ai"`, and `60+` extended PHI / DICOM / F06 / homoglyph / fullwidth / zero-width / Vietnamese payloads.

---

## 2. Verification of All 6 Prior `AUDIT_V2134.md` Findings (`2 P1`, `3 P2`, `1 P3`)

| Prior ID | Location in `f8332fe` | Status | Adversarial Verification Evidence |
|---|---|---|---|
| `P1-1` | `ivn/nav_export.py:476-482, 592-601, 761-763, 798-800, 819` | **CLOSED** | `_check_plan` enforces `type(plan.provenance) is dict and set(plan.provenance) == _PROV_KEYS` (`line 592`) and validates `generator`, `source`, `created_utc` (`allow_iso_utc=True`), and `generator_version` through `_validate_clean_nav_str` (`lines 596-601`, 0 echo); `loads` calls `_check_plan` (`line 762`), blocking tampered JSON `"generator": "PatientID=DEMO"` with 0 echo. `_check_implant` re-validates `im.drill` and `im.sleeve` via `_opt_dict` (`lines 476-482`), blocking post-construction `NaN`/`Inf`/negative/bool/extra-key mutations across `dumps`, `xnav_export_dict`, `navident_research_dict`, and `gpi_dumps`. `_gpi_frame` (`line 799`) and `_gpi_markers` (`line 819`) validate every marker ID via `_validate_clean_nav_str(..., "marker_id")` with 0 echo. |
| `P1-2` | `ivn/nav_export.py:235-372` | **CLOSED** | `_NAV_RAW_DICOM_GROUP_TAG_RE` (`lines 235-239`) blocks parenthesized, comma-separated, and 8-hex DICOM tags for groups `0008`, `0010`, `0020`, `0032`, `0038`, `0040`. `_NAV_EXTRA_F06_RE` (`lines 248-258`), `_NAV_IPA_SMALLCAP_MAP` (`lines 262-285`), `_fold_nav_text` (`lines 319-324`), and `_NAV_EXTRA_VN_F06_COMPACT_RE` (`lines 259-261`) block all 15/15 prior ASCII & Unicode/IPA/Vietnamese bypasses (`"00100010"`, `"00100020"`, `"0010,0010"`, `"(0020,000D)"`, `"(0020,000E)"`, `"(0040,1001)"`, `"H=U"`, `"H+U"`, `"H*U"`, `"G=V"`, `"gia_tri_xam"`, `"H\u22c5U"`, `"H\u00b7U"`, `"\u029c\u1d1c"`, `"giá trị xám"`, `"đậm độ xương"`) + 60+ extended fullwidth/homoglyph/zero-width/workflow attacks with 0 echo. `_NAV_WIN_DRIVE_RE = re.compile(r"(?<!\w)[A-Za-z]:(?![ \t]+\S)")` (`line 288`) + `_NAV_PROSE_LETTER_COLON_RE` (`line 289`) pass `"Hàm dưới: răng 46"`, `"Site A: tooth 46"`, and `"Hàm trên: vùng răng 15 - 16"` roundtrip while blocking `"C:\\Users\\pt\\scan.dcm"`, `"D:/scan.dcm"`, `"C:secret.dcm"`, and `"C:"`. |
| `P2-1` | `ivn/nav_export.py:981-995` | **CLOSED** | `_bsp_implant_matrix` validates `abs(abs(float(A[:3, 2] @ ax)) - 1.0) <= chk_tol` (`line 987`) and `max(|A[:3, 3] - plat|) <= chk_tol` (`line 989`), rejecting `diag(-1, 1, -1, 1)` at non-zero platform and `45°` Y-tilted `SE(3)` matrices while preserving the `tests/test_v2_48_nav_export_frames.py:238` standalone contract (`A = I` at `(0,0,0)` with `axis_lps = (0,0,-1)`); `_check_implant` (`line 472`) enforces strict `cz == +axis_lps` on all plan-level exports (`dumps`, `loads`, `xnav_export_dict`, `navident_research_dict`, `gpi_dumps`, `xnav_roundtrip_report`). |
| `P2-2` | `ivn/multi_implant.py:1380, 1443, 1447` | **CLOSED** *(residual `NEW-P2-1` below)* | Applying `+ _BOUNDARY_ULP_TOL_DEG` (`1e-11°`, `line 1380`) and `- _BOUNDARY_ULP_TOL_MM` (`1e-12 mm`, `lines 1443, 1447`) closes the exact-boundary ULP flip: **`100/100`** random `SE(3) ±1000 mm` poses (`seed=134`) pass on `_closed_box((4.0, -5.0, -2.0), (10.0, 5.0, 12.0))` at `min_adjacent_clearance_mm=2.0`, while `3.9999` (`1.9999 mm` gap) and `4.0 - 1e-7` still fail closed. See `NEW-P2-1` below for a separate ~0.5%–1.5% `_cp_tetra` sliver false-collision found on `21 mm`-tall unsubdivided CAD boxes spanning the sleeve. |
| `P2-3` | `ivn/multi_implant.py:566-592, 782-808, 825-879` | **CLOSED** | `SurfaceDistanceResult.__post_init__` (`lines 566-591`) enforces exact runtime type, finite non-bool `distance_mm >= 0`, strict `bool` `overlap`, `overlap=True => distance_mm == 0.0`, `overlap=False => distance_mm > 0 and penetration_depth_mm is None`, and valid `exactness`; `GuidePair.__post_init__` (`lines 794, 798`) re-runs `SurfaceDistanceResult.__post_init__` (catching `object.__new__` bypasses); `CommonPathCheck.__post_init__` (`lines 835-848`) enforces `len(deviations_deg) == len(drill_depths) >= 2`, strict `type(d) is DrillDepth`, and `len(pairs) == n_sites * (n_sites - 1) // 2`. |
| `P3-1` | `ivn/nav_export.py:1202-1206, 1245-1248` | **CLOSED** | `_update_worst` (`lines 1202-1206`) immediately raises `NavExportError` if `not math.isfinite(val)`, and the final threshold gate (`lines 1245-1247`) additionally checks `(not math.isfinite(worst[k])) or worst[k] > tol`. Verified fail-closed under monkeypatched `axis_angle_deg -> float("nan")`. |

---

## 3. Blocking Findings (`P0`: 0, `P1`: 0)

None. All `P0` and `P1` safety, geometry, frame, approval, and plain-type PHI/DICOM/F06 invariants hold.

---

## 4. Non-Blocking New Findings (`P2`: 2, `P3`: 1)

### `NEW-P2-1` (`ivn/multi_implant.py:295-322, 1188-1215, 1290-1297`) — `_cp_tetra` Float64 Determinant Sign Cancellation on High-Aspect-Ratio (`21 mm × 1e-5 mm`) Sliver Tetrahedra Causes ~0.5%–1.5% Conservative False `adjacent_sleeve_collision` Flips Under `SE(3) ±1000 mm`

- **Severity Rationale (`P2`, non-blocking):** Fails strictly in the conservative / fail-closed direction (`overlap=True`, `distance_mm=0.0`, `compatible=False`; **`0/1400`** false-passes on `1e-5..0.5 mm` true overlaps with `seed=99`), does **not** occur on subdivided tooth meshes (`0/200` false collisions when the same box is subdivided into `3 mm` Z-slabs) or on frustum-frustum `implant_surface_distance_mm` (`0/6500` across parallel, skew, tapered, and parallel-generator pairs), and only affects ~`1/200`–`3/200` random `SE(3)` orientations of unsubdivided `21 mm` CAD triangles whose straight edge runs parallel to a cylindrical sleeve.
- **Root Cause:** When `_gjk_local_frustum_triangle` (`line 1211`) converges on a curved sleeve rim (`r = 3.0 mm`, `z in [-7, -3]`) against a `21 mm` straight triangle edge (`face 6` at `y = +5.0`, `x in [4.2, 10.2]`, `z in [-9, 12]`, true distance `> 3.40 mm`), the 4 Minkowski-difference simplex vertices form a `21 mm × 1e-5 mm × 1e-5 mm` sliver clustered at distance `~3.40 mm` from the origin (`dot(p_i, p_0) ≈ +11.6 > 0`). In `_cp_tetra` (`lines 302-320`), float64 cancellation in `n = np.cross(pj - pi, pk - pi)` and `side_o = float(np.dot(n, po - pi))` produces inconsistent signs across the 4 identically oriented faces (`+3.45e-15`, `+4.50e-15`, `-6.44e-15`, `-3.05e-13`) that accidentally match the signs of `side_0 = np.dot(n, -pi)` while `abs(side_o) / (||n|| * ||po - pi||)` ranges from `5.1e-12` to `2.3e-10 > 1e-12`, causing `_cp_tetra` to return `(None, [0, 1, 2, 3])` (`inside_gjk = True`). (Separately, on `3 mm`-subdivided meshes, `_gjk_local_frustum_triangle` line 1202 can stall with duality gap `~8.5e-8 mm > _BOUNDARY_ULP_TOL_MM = 1e-12 mm`, returning conservative lower bound `0.999999915 mm` for an exact `1.0 mm` gap.)
- **Deterministic Reproducer:**
  - **Inputs & Seed:** `slv = SleeveSpec(3.0, 6.0, 4.0, 3.0, None)`, `s1` (`FDI 45`, `D=4, L=10` at `(0,0,0)`), `s2` (`FDI 46`, `D=4, L=10` at `(25,0,0)`), `v_box, f_box = _closed_box((4.2, -5.0, -9.0), (10.2, 5.0, 12.0))` (true implant clearance `2.20 mm > 2.00 mm`, true sleeve clearance `1.20 mm > 0.50 mm`), `rng = np.random.default_rng(42)`, pose `k = 110` (`T[:3,:3] = Rotation.random(random_state=rng).as_matrix()`, `T[:3,3] = rng.uniform(-1000.0, 1000.0, size=3)`).
  - **Expected (and actual at `np.eye(4)`):** `compatible == True`, `adjacent_clearances_mm == (1.2,)`, `violations == ()`.
  - **Actual at pose `k = 110`:** `compatible == False`, `adjacent_clearances_mm == (0.0,)`, `violations == ('R45:adjacent_sleeve_collision',)` (also `3/200` poses at `x0 = 4.0`).
- **Recommended Follow-Up Fix:** In `_cp_tetra` (`ivn/multi_implant.py:298-321`), mark `degenerate = True` (never return `None`) whenever the 4 face determinants `side_o` fail strict sign/magnitude consistency (`min(side_os) * max(side_os) <= 0.0` or `min(abs(s) for s in side_os) <= 0.25 * max(abs(s) for s in side_os)`) or when a separating hyperplane witnesses `min(float(np.dot(p, pts[0])) for p in pts) > 0.0`.

### `NEW-P2-2` (`ivn/nav_export.py:154, 496, 790-795, 866-869`) — `_gpi_frame` Lacks Exact `type(...) is dict` / `type(...) is str` Guards on `frame` Keys & Constants (`SpoofEqStr` Subclass Leak in `gpi_dumps`), and `_opt_dict` / `_num` Echo Rejected Keys/Values in Local Exception Messages

- **Severity Rationale (`P2`, non-blocking):** Every plain `str` and plain `dict` attack (including JSON loads, CLI/UI strings, and post-construction plain-dict mutations) is blocked fail-closed. Reaching the `gpi_dumps` JSON output requires in-process Python code passing a custom `str` subclass overriding `__eq__`, `__ne__`, and `__hash__` simultaneously; `_opt_dict` / `_num` block export (`raise NavExportError`) and only echo the rejected key/scalar inside the local exception string.
- **Deterministic Reproducer:**
  1. Define `class SpoofEqStr(str)` whose `PyUnicode` buffer is `"PatientID=DEMO"` while `__eq__` / `__ne__` / `__hash__` compare as `"CBCT_LPS"` (and key `SpoofEqStr("PatientName=NguyenVanA", "source")`). Passing `frame = {SpoofEqStr("PatientName=NguyenVanA", "source"): SpoofEqStr("PatientID=DEMO", "CBCT_LPS"), "target": "GPI_MARKER", "unit": "mm", "matrix_4x4": np.eye(4).tolist(), "marker_ids": ["M1", "M2", "M3"]}` to `gpi_dumps(plan, frame=frame, markers=gpi_m)`:
     - **Expected:** `raise NavExportError` (0 echo).
     - **Actual:** Returns GPI JSON containing `"PatientName=NguyenVanA": "PatientID=DEMO"` because `_gpi_frame` (`lines 791-794`) uses `isinstance(frame, dict)` and `!=` without `type(...) is str`, and `gpi_dumps` (`line 867`) serializes `{**frame, ...}` via C `json.dumps` without roundtripping through `gpi_loads`.
  2. Mutating `plan.implants[0].drill["PatientID=DEMO"] = 1.0` and calling `dumps(plan)` / `xnav_export_dict(plan, image_position=(0,0,0))`:
     - **Expected:** `raise NavExportError` with 0 echo of `"PatientID=DEMO"`.
     - **Actual:** `raise NavExportError("drill: khóa lạ ['PatientID=DEMO']")` (`line 496`; similarly `_num` `line 154` echoes `{x!r}` when `drill["diameter_mm"] = "PatientID=DEMO"`).
- **Recommended Follow-Up Fix:** In `_gpi_frame`, enforce `type(frame) is dict`, `all(type(k) is str for k in frame)`, and `type(frame[k]) is str` for `"source"`, `"target"`, `"unit"` (and call `gpi_loads` inside `gpi_dumps`); in `_opt_dict` (`line 496`) and `_num` (`line 154`), omit `{sorted(extra)}` and `{x!r}` from error strings.

### `NEW-P3-1` (`ivn/nav_export.py:61, 539, 576, 987`) — `_SHA_RE` Trailing-Newline `$` Anchor (`65`-Char `volume_sha256` Accepted) and `O(theta^2)` Dot Check in Standalone `_bsp_implant_matrix`

- **Details:**
  1. `_SHA_RE = re.compile(r"^[0-9a-f]{64}$")` (`line 61`) uses `$` rather than `\Z` and `make_image` (`line 539`) checks `isinstance(volume_sha256, str)` rather than `type(volume_sha256) is str`. Consequently, `make_image(volume_sha256="a" * 64 + "\n", modality="CBCT")` succeeds with a 65-character string ending in `\n` (and roundtrips through `dumps`/`loads`). No PHI can be encoded beyond a single trailing `\n`, but `\Z` + `type(volume_sha256) is str` should be enforced.
  2. `_bsp_implant_matrix` (`line 987`) checks `abs(abs(float(A[:3, 2] @ ax)) - 1.0) > chk_tol` (`1e-9`), which has `O(theta^2)` sensitivity (`1 - cos(theta) <= 1e-9` up to `theta ≈ 4.47e-5 rad` / `0.00256°` for Y-axis tilts) in standalone `xnav_implant_matrix` calls. Output matrix `C` has `0.0` error because `M` is built from `-im.axis_lps` and `A[:3, 1]`, and `_check_implant` (`line 472`) already enforces `O(theta)` `max(|cz - z|) <= 1e-9` on all plan exports; replacing line 987 with `float(np.linalg.norm(np.cross(A[:3, 2], ax))) > chk_tol` gives `O(theta)` sensitivity while still preserving `tests/test_v2_48_nav_export_frames.py:238`.

---

## 5. Verdict & Critical-Path Recommendation

- **VERDICT: `PASS` (`P0: 0 | P1: 0 | P2: 2 | P3: 1`).**
- All **6/6** prior `AUDIT_V2134.md` findings (`2 P1`, `3 P2`, `1 P3`) and all **7/7** original `XA-CORE-GEO4` findings are genuinely closed without regressions (`715 passed, 0 failed` across 9 pytest suites + full adversarial probe suite).
- `V2-134 R2 @ f8332fe` is **APPROVED to proceed** (pending Lead's final headless `PythonSlicer 3.9.10` `real_lower`/`real_upper` execution and commit) so `V2-113` is unblocked; `NEW-P2-1`, `NEW-P2-2`, and `NEW-P3-1` can be tracked as non-blocking follow-up hardening items.
