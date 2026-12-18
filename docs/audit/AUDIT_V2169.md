VERDICT: FAIL

# Independent Opposite-Model Adversarial Audit — `AUDIT-V2169` (`V2-169-P1-CANAL-CASESTORE`)

- **Audited Commit SHA:** `920abf69` (`Carbon High`, branch `team/AUDIT-V2169`)
- **Main Base SHA:** `9bbd2f86`
- **Auditor:** Independent Opposite-Model Adversarial Core P1 Auditor (`Neon Extra` on `gultra2`) — strictly read-only on codebase (`0` edits to `ivn/`, `slicer/`, `tests/`, `scripts/`, `outputs/`)
- **Finding Counts:** `P0: 0 | P1: 2 | P2: 5 | P3: 4`
- **Verdict Basis:** **`VERDICT: FAIL`** because **`P1 = 2 > 0`** (blocking clinical-safety continuity bypass in `ivn/canal.py` and Cyrillic homoglyph PHI/F06 bypass emitting `"phi_free": true` across `ivn/bridge.py`, `ivn/crown_tibase.py`, and `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py`). All 10 targeted Astra `XA-VERIFY-FIXES` baseline vectors (`P1-05`, `P1-09`, `P1-10`, `P1-11`, `P2-23`, `P2-24`, `P2-30`, `P2-31`, `P3-32`, `P3-38`) themselves are closed, but deeper adversarial probes exposed 2 blocking `P1` bypasses plus `5 P2` and `4 P3` hardening defects.

---

## 1. Static Gates, Pytest & Verification Scope

- **Static Gates (ALL PASS in `AUDIT-V2169`):**
  - `python3 scripts/check_portability.py ivn slicer scripts` → `OK: 0 portability violations found.`
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` → `Windows readiness: 276 files, 0 findings (advisory)`
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) + zero legacy ortho branding across all 10 modified Python files (`ivn/canal.py`, `ivn/case_store.py`, `ivn/sinus_lift.py`, `ivn/bridge.py`, `ivn/crown_tibase.py`, `ivn/graft_region.py`, `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py`, `slicer/ImplantVN/ImplantVNLib/logic/sinus_step.py`, `tests/test_v2_96_graft_volume_and_sinus_augmentation_qc.py`, `tests/test_v2_169_astra_p1_canal_casestore_sinus_bridge_hotfix.py`) → `AST_39_OK 10` (`python=3.14.6`), `0` forbidden branding tokens.
- **Pytest (In-Sandbox `python3 3.14.6`, `ivn.__file__` verified strictly inside `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2169/ivn/__init__.py`):**
  - Because the audit CLI sandbox lacks `pydicom` and blocks external paths (`.venv`, `PythonSlicer`, external demo bundles), sandbox pytest ran with an in-memory Part-10 `pydicom` shim (deleted after audit):
    - `test_v2_169_astra_p1_canal_casestore_sinus_bridge_hotfix.py` + `test_v2_96_graft_volume_and_sinus_augmentation_qc.py` → **`242 passed, 2 skipped, 0 failed`** (`3.07s`).
    - 5-suite regression (`test_v2_169`, `test_v2_120`, `test_v2_103`, `test_v2_96`, `test_v2_91`) → **`420 passed, 8 skipped, 0 failed`** (`28.12s`).
  - Lead separately verified **`446 passed, 0 failed`** on `.venv 3.14.6` (real `pydicom`) + headless **`PythonSlicer 3.9.10`** on `real_lower`/`real_upper` at `920abf69`.
- **Verification Level:** Independent static gates + synthetic/analytical adversarial probes in sandbox (coupled with Lead's `.venv 3.14.6` + `PythonSlicer 3.9.10` `real_lower`/`real_upper` runs); **not clinically validated**.

---

## 2. Confirmed Astra `XA-VERIFY-FIXES` Closures

| Astra ID | Target File(s) | Baseline Vector Verification |
|---|---|---|
| **`P3-32`** | `ivn/canal.py:1061-1064` | Uncertified `CanalPath` (`mask_coverage_certified != True`) fails closed (`GeometryError`) BEFORE empty-mask early return (`line 1083`). |
| **`P1-05`** | `ivn/canal.py:1105-1158` | Corridor filtering runs BEFORE per-side 26-CC labeling; outside-corridor Z/Y/midline detour loops cannot merge a 5 mm gap into `n_comp_side == 1`; intact control passes; `SE(3) 1000 mm` axial yaw + shift preserves `sides` bit-identically. *(See `P1-1` for residual staircase bypass.)* |
| **`P1-09`** | `ivn/case_store.py:378-384,637-640,939,1377-1380,1406-1409` | Duplicate JSON keys (including Unicode escapes `"revok\u0065d"`) fail closed with `CaseError` across consent, manifest, audit log, and plan. *(See `P2-1` for `NaN`/`Infinity`/`1e400`.)* |
| **`P2-23`** | `ivn/case_store.py:766-844` | `register_source` rejects file-in-registered-dir, dir-containing-registered-file, `raw/` overlap, orphan files, and symlink `case_dir` BEFORE writing. *(See `P2-2` for symlink `audit.log` & `load_case_plan`.)* |
| **`P2-24`** | `ivn/case_store.py:359-371,1150-1286` | Non-empty `(0400,0500)`, `(FFFA,FFFA)`, `(0088,0200)`, and nested `OB`/`OW`/`UN` (including all-null bytes and deferred `>65 KB` on closed `BytesIO`) are flagged with `0` PHI echo. *(See `P2-3` for top-level `(0042,0011)` `OB` & `UN`.)* |
| **`P1-10`** | `ivn/sinus_lift.py:1854-1930,2023-2031` | Contradictory grids (`0.001 mm` peak, volume-matched pancake, volume-starved spike, bloated dome, out-of-band `+-5%` / `+-unc`, and `NaN`/`Inf`/`bool`/`10**400`) all fail closed (`SinusLiftError`). *(See `P2-4` & `P3-3`.)* |
| **`P1-11` / `P2-31`** | `bridge.py`, `crown_tibase.py`, `graft_region.py`, `multi_implant_step.py`, `sinus_step.py` | All 14 ASCII/Vietnamese `ScheduledProcedureStepID*` / `PerformedProcedureStepID*` / `giá trị xám` / `độ xám` payloads rejected across all 7 entry points with `0` echo. *(See `P1-2` for Cyrillic homoglyph bypass & `P2-5` for plain-ASCII variants.)* |
| **`P2-30`** | `ivn/bridge.py:2743-2770,2939-2944`, `ivn/crown_tibase.py:3079-3099` | Across 60 random 3D `SE(3) 1000 mm` transforms, exact boundary bridge (`h=4, A=16, Z=32/3`) & Ti-base (`wall=2, cap=3`) PASS `60/60`, while `h=4-1e-12`, `cap=3-1e-12`, `wall=2-1e-12`, and `pontic_comp=0.5+1e-12` FAIL `60/60` (and across orthogonal `+1000 mm` shifts). *(See `P3-2`.)* |
| **`P3-38`** | `ivn/bridge.py:516-531`, `ivn/crown_tibase.py:1294-1308`, `multi_implant_step.py:531-546` | Clean Vietnamese NFC & NFD colon labels (`"Hàm dưới: răng 46"`, `"Vị trí: răng 36"`) PASS, while Windows drive paths (`C:\Users\Alice`, `C：secret`, `C:`) remain blocked with `0` echo. *(See `P3-1`.)* |

---

## 3. Blocking Findings (`P1`: 2)

### `[P1-1]` `ivn/canal.py:1202-1210, 1256-1267` — Thick-tube multi-island staircase bypasses `cum_jump_tr <= tol_trans` and `_step_limit_for_gap` (fail-open canal continuity)

- **Root Cause:** In `canal_continuity_from_mask`, both the chain-builder hop check `d_tr = _min_transverse_dist_2d(grp_info["hi_pts"], cb["lo_pts"])` (`ivn/canal.py:1258`) and `_chain_consec_ok` (`ivn/canal.py:1208`) measure **nearest edge-to-edge voxel distance** rather than centroid/medial shift or overall chain transverse excursion. For a realistic mandibular canal tube radius `r = 1.5 mm` (`3.0 mm` diameter), disconnected islands stepping `2.5 mm` transversely at every hop overlap by `0.5 mm` in their transverse cross-sections, yielding **`d_tr == 0.0` and `cum_jump_tr == 0.0` at every hop**.
- **Clinical Safety Impact:** Five disconnected canal islands drifting **`10.0 mm`** transversely (`3.3x` default `tol_trans = 3.0 mm`, **`20x`** explicit `corridor_mm = 0.5 mm`) are merged into one continuous chain and falsely certified continuous by `require_continuous()` — at origin, under `SE(3) 1000 mm`, at `sp = 0.5 mm` with `max_gap_mm = 0.0`, and even when a certified `CanalPath` (`radii_mm = 2.0 mm`) is supplied (`7.0 mm` transverse drift across 4 islands inside the `8.02 mm` corridor diameter).
- **Minimal Repro:**
  ```python
  import math, numpy as np
  from ivn.canal import CanalPath, canal_continuity_from_mask
  from ivn.geom.grid import LabelMap
  from ivn.pano import ArchCurve

  def run_case(yaw_deg=0.0, shift=(0.0, 0.0, 0.0), use_path=False):
      n = 61
      s = np.linspace(0.0, 60.0, n)
      th = math.radians(yaw_deg)
      R = np.array([[math.cos(th), -math.sin(th), 0.0],
                    [math.sin(th),  math.cos(th), 0.0],
                    [0.0,           0.0,          1.0]])
      sh = np.asarray(shift, dtype=float)
      pts = np.column_stack([s - 30.0, np.zeros(n), np.zeros(n)]) @ R.T + sh
      arch = ArchCurve(
          control_points_lps=pts[[0, 30, 60]], sample_points_lps=pts,
          sample_tangents_lps=np.tile([1.0, 0.0, 0.0], (n, 1)) @ R.T,
          sample_buccal_normals_lps=np.tile([0.0, -1.0, 0.0], (n, 1)) @ R.T,
          sample_s_mm=s, arc_length_mm=60.0, midline_s_mm=30.0, arch_jaw="lower",
      )
      Z, Y, X = np.meshgrid(np.arange(-2, 23), np.arange(-7, 8), np.arange(-31, 32), indexing="ij")
      data = np.zeros_like(X, dtype=bool)
      islands = ([(36, 40, 3.5), (42, 46, 6.0), (48, 52, 8.5), (54, 58, 10.5)]
                 if use_path else
                 [(36, 39, 3.0), (41, 44, 5.5), (46, 49, 8.0), (51, 54, 10.5), (56, 59, 13.0)])
      for s0, s1, zc in islands:
          data |= (X >= s0 - 30) & (X <= s1 - 30) & (Y**2 + (Z - zc)**2 <= 1.5**2 + 1e-9)
      aff = np.eye(4); aff[:3, :3] = R; aff[:3, 3] = R @ np.array([-31.0, -7.0, -2.0]) + sh
      path = CanalPath(np.array([[6.0, 0.0, 7.0], [18.0, 0.0, 7.0], [29.0, 0.0, 7.0]]), radii_mm=2.0) if use_path else None
      cont = canal_continuity_from_mask(
          LabelMap(data, aff), arch, site_s_mm=48.0, window_mm=9.0 if use_path else 10.0,
          max_gap_mm=2.0, corridor_mm=None if use_path else 0.5, path=path,
      )
      return cont.require_continuous()  # Expected GeometryError; returns 1.0 (FALSE PASS)!

  print("origin 10mm drift:", run_case(0.0, (0, 0, 0)))              # 1.0 (FALSE PASS)
  print("SE3 1000mm 10mm drift:", run_case(37.3, (1000, -1000, 1000)))  # 1.0 (FALSE PASS)
  print("certified path 7mm drift:", run_case(use_path=True))        # 1.0 (FALSE PASS)
  ```
- **Observed Result:** All three calls return `1.0` (`FALSE PASS`); an additional `sp = 0.5 mm, max_gap_mm = 0.0, corridor_mm = 0.5 mm` variant (`10.0 mm` drift) returns **`0.0` (`FALSE PASS`)**.
- **Required Fix:** Measure inter-component hop distance and cumulative chain drift using station transverse **centroids/medians** (and enforce an explicit maximum chain transverse excursion relative to the anchor centerline / `tol_trans`), not edge-to-edge nearest voxel distance alone.

---

### `[P1-2]` `ivn/bridge.py:592-645, 663-666`, `ivn/crown_tibase.py:1369-1422, 1440-1443`, `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py:607-660, 678-681` — Cyrillic/Greek homoglyph bypass defeats `P1-11` & `P2-31` and emits verbatim with `"phi_free": true`

- **Root Cause:** Unlike the shared `ivn/phi_f06_guard.py` (which applies `_CONFUSABLE_MAP` for Cyrillic/Greek lookalikes), `_v291_fold_ascii` (`ivn/bridge.py:592-597`), `_tb_fold_ascii` (`ivn/crown_tibase.py:1369-1374`), and `_sum_fold_ascii` (`multi_implant_step.py:607-612`) perform only NFKC + strip `Cf` + dash translation + `đ->d` + strip `Mn`, after which `compact = re.sub(r"[^A-Za-z0-9]+", "", ascii_folded).lower()` silently drops non-ASCII characters. Replacing a single character with Cyrillic `р` (`U+0440`) or `а` (`U+0430`) breaks the regex token match so the identifier passes all PHI and F06 checks.
- **Security / Governance Impact:** Every newly added `P1-11` (`ScheduledProcedureStepID`, `PerformedProcedureStepID`) and `P2-31` (`gia_tri_xam`, `độ xám`) guard is trivially bypassed with a 1-character confusable substitution, and `bridge_and_tibase_biomechanics_summary` serializes the raw payload verbatim while certifying **`"phi_free": true`**. (`ivn/graft_region.py` and `sinus_step.py` reject these via strict ASCII-only ID checks.)
- **Minimal Repro:**
  ```python
  import json, numpy as np
  from ivn.bridge import evaluate_bridge_connector_and_pontic_qc
  from ivn.crown_tibase import verify_tibase_axial_seating_and_chimney_clearance
  from ImplantVNLib.logic.multi_implant_step import bridge_and_tibase_biomechanics_summary

  bv = np.array([[0,0,-2],[10,0,-2],[10,4,-2],[0,4,-2],[0,0,2],[10,0,2],[10,4,2],[0,4,2]], dtype=float)
  bf = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]], dtype=np.int64)
  cv = np.array([[-4,-4,0],[4,-4,0],[4,4,0],[-4,4,0],[-4,-4,8],[4,-4,8],[4,4,8],[-4,4,8]], dtype=float)
  for bad in ("ScheduledProcedureSte\u0440ID-Q7", "PerformedProcedureSte\u0440ID-Q7", "gia_tri_x\u0430m_850", "độ x\u0430m 850"):
      rb = evaluate_bridge_connector_and_pontic_qc(
          bv, bf, span_start_lps=(0,2,0), span_end_lps=(10,2,0), occlusal_axis_lps=(0,1,0),
          min_connector_area_mm2=10.0, min_section_modulus_mm3=8.0, min_occluso_gingival_height_mm=3.0, bridge_id=bad,
      )
      rc = verify_tibase_axial_seating_and_chimney_clearance(
          cv, bf, tibase_platform_lps=(0,0,0), tibase_axis_lps=(0,0,1),
          chimney_radius_mm=2.0, chimney_height_mm=5.0, min_radial_wall_mm=2.0, min_occlusal_cap_mm=3.0, crown_id=bad,
      )
      sm = bridge_and_tibase_biomechanics_summary(bridge_qc=rb, tibase_qc=rc)
      assert sm["phi_free"] is True and sm["bridge"]["bridge_id"] == bad and sm["tibase"]["crown_id"] == bad
  ```
- **Observed Result:** All 4 payloads pass all 3 public APIs and emit verbatim inside `bridge_and_tibase_biomechanics_summary` with `"phi_free": true`.
- **Required Fix:** Fold confusables using `ivn/phi_f06_guard.py` (`_CONFUSABLE_MAP`) or delegate ID validation directly to `ivn/phi_f06_guard.py`, and reject mixed-script Cyrillic/Greek identifiers on Vietnamese/Latin clinical IDs.

---

## 4. Non-Blocking Findings (`P2`: 5)

### `[P2-1]` `ivn/case_store.py:611, 637-642, 939, 1377-1382, 1406-1412` — Non-RFC-8259 `NaN`/`Infinity`/`1e400` accepted across all 4 `json.loads` gates + raw `UnicodeDecodeError` leaks
- **Detail:** All 4 `json.loads` call sites (`_load_manifest:637`, `_verify_audit_log_binding:939`, `assert_purpose:1377`, `load_case_plan:1406`) add `object_pairs_hook=_no_duplicate_object_pairs` but omit `parse_constant` and `parse_float` (unlike `ivn/catalog.py:97-106`), and `_manifest_canonical_bytes:611` / `_atomic_write_json:408` / `_append_audit:403` omit `allow_nan=False`. Furthermore, `_load_manifest:641` and `assert_purpose:1381` catch `(OSError, json.JSONDecodeError)` without `UnicodeDecodeError`, leaking raw `UnicodeDecodeError` instead of `CaseError` on invalid UTF-8 bytes.
- **Repro:**
  - `consent_and_rights.json` = `'{"purposes_allowed":["internal_dev"],"revoked":false,"x":NaN,"y":Infinity,"z":-Infinity,"big":1e400}'` → `assert_purpose(c, "internal_dev")` **PASSES**.
  - Appending `'{"t":"2026-01-01T00:00:00Z","event":"note","a":NaN,"b":Infinity}\n'` to `audit.log` → `verify_integrity(c)` **PASSES**.
  - `raw/manifest.json` with `"extra": NaN` (valid HMAC + matching `audit.log`) → `compute_manifest_sha256(c)` and `verify_integrity(c, expected_manifest_sha256=...)` **PASS**.
  - `plan/plan.json` with `"extra_nan": NaN` → `load_case_plan(c, cat)` **PASSES** returning `float('nan')`.
  - Writing `b"\xff\xfe\x00invalid"` to `consent_and_rights.json` or `raw/manifest.json` raises raw `UnicodeDecodeError` (not `CaseError`).
- **Fix:** Pass strict `parse_constant` (reject `NaN`/`Infinity`/`-Infinity`) and `parse_float` (reject non-finite `1e400`) to all 4 `json.loads`, `allow_nan=False` to all `json.dumps`, and catch `UnicodeDecodeError`.

### `[P2-2]` `ivn/case_store.py:399-403, 898, 1400-1404` — Symlink write-through on `audit.log` in `register_source` & unchecked symlink `case_dir` in `load_case_plan`
- **Detail:** `register_source` never checks `(cdir / "audit.log").is_symlink()`, and `_append_audit` (`lines 401-403`) opens `audit.log` in `"a"` mode without a symlink check. Planting a symlink at `<case_dir>/audit.log -> /external/victim.txt` causes `register_source` to copy source data into `raw/`, overwrite `raw/manifest.json`, and **append 529 bytes (including `manifest_sha256` & `manifest_hmac_sha256`) directly into the external target file**. Separately, `load_case_plan` (`lines 1402-1404`) checks `path.parent.is_symlink() or path.is_symlink()` but omits `Path(case_dir).is_symlink()`, accepting a symlinked `case_dir`.
- **Repro:**
  ```python
  c4 = create_case(tdp, "IVN-AUDIT-04")
  victim = tdp / "external_victim.txt"; victim.write_text("INIT\n", encoding="utf-8")
  (c4 / "audit.log").unlink(); os.symlink(victim, c4 / "audit.log")
  src = tdp / "scan.stl"; src.write_bytes(b"solid t\nendsolid t\n")
  register_source(c4, "ios_lower", src)  # writes 529 bytes to victim!
  # And for load_case_plan:
  sym = tdp / "IVN-SYM-09"; os.symlink(valid_case_dir, sym)
  load_case_plan(sym, cat)  # ACCEPTED!
  ```
- **Fix:** Reject `(cdir / "audit.log").is_symlink()` in `register_source` BEFORE any disk writes AND inside `_append_audit`; reject `Path(case_dir).is_symlink()` in `load_case_plan`.

### `[P2-3]` `ivn/case_store.py:1193-1219, 1271-1281` — Top-level `(0042,0011)` `EncapsulatedDocument` (`OB` PDF), non-container `VR=UN`, and deferred `>65 KB` unreadable elements bypass `scan_dicom_identifiers`
- **Detail:** `_scan_dataset` only inspects `VR in {"OB", "OW", "UN"}` when `in_opaque_container=True` (`lines 1201, 1271`). A DICOM carrying `(0042,0011)` `EncapsulatedDocument` (`VR=OB`, e.g. embedded PDF containing patient name & DOB) or any unlisted even-group `VR=UN` tag (`(0008,9999)`) at top level or inside a standard sequence returns **`findings == []`**. Likewise, when `ds[tag]` raises on an unavailable deferred `>65 KB` stream (`lines 1193-1219`) for a non-PS3.15 `OB`/`UN`/`SQ` tag outside the 3 named containers, `_scan_dataset` silently `continue`s (`findings == []`).
- **Repro:** Write a Part-10 DICOM with `PatientName="IVN-OPAQUE-01"`, `PatientID="IVN-OPAQUE-01"`, `(0042,0011) OB b"%PDF-1.4 Patient: Nguyen Van A DOB: 1980-01-01"`, and `(0008,9999) UN b"PatientName=Tran Thi B, Phone=0912345678"` → `scan_dicom_identifiers(dcm_dir, "IVN-OPAQUE-01")` returns **`[]`**. Passing a closed-`BytesIO` dataset with deferred `>65 KB` `(0042,0011) OB` to `_scan_dataset` also returns **`[]`**.
- **Fix:** Add `(0x0042, 0x0011)` (`EncapsulatedDocument`) to `_OPAQUE_PAYLOAD_SUBTAGS`, flag non-pixel `VR == "UN"` anywhere in the dataset, and fail closed in `except Exception:` (`line 1193`) whenever a deferred non-pixel element with `raw_len != 0` cannot be read.

### `[P2-4]` `ivn/sinus_lift.py:1869-1874, 1921-1930, 2023-2036` — Option A `5%` height under-reporting window & unbounded `discretization_uncertainty_mm3` weaken `SinusLiftResult` consistency
- **Detail:**
  1. When `SinusLiftResult.elevation_height_mm = 4.2 mm` strictly exceeds `max_lift_height_mm = 4.0 mm`, attaching a volume-consistent 2D grid with `peak_grid = 4.0 mm` (`-4.76%`, inside the `+-5%` Option A height tolerance at `line 1925`) passes `_tenting_grid`, and `line 2036` evaluates `_tenting_failures(peak, ...)` ONLY against `peak = 4.0 <= 4.0`, returning **`status = "PASS"`** (`failure_reasons = ()`).
  2. `discretization_uncertainty_mm3` is only checked for `>= 0.0` (`line 1871`), so setting `planned_volume_mm3 = 500.0, discretization_uncertainty_mm3 = 500.0` neutralizes `abs(f_vol - f_pvol) > f_tol_v` (`line 2028`), allowing a `16.69 mm^3` grid (`30x` smaller!) to return **`status = "PASS"`**.
- **Repro:** Construct `SinusLiftResult(elevation_height_mm=4.2, planned_volume_mm3=v4, ...)` with a cone grid of `peak = 4.0, vol = v4` and call `evaluate_sinus_membrane_tenting_qc(..., max_lift_height_mm=4.0)` → returns `status='PASS', peak_lift_mm=4.0, failure_reasons=()`. Construct `SinusLiftResult(elevation_height_mm=4.0, planned_volume_mm3=500.0, planned_volume_cm3=0.5, discretization_uncertainty_mm3=500.0, ...)` with a `16.69 mm^3` cone grid (`peak = 4.0`) → returns `status='PASS'`.
- **Fix:** Check `max(peak, declared_elev)` against `height_limit` (so declared `elevation_height_mm > max_lift_height_mm` cannot PASS via a `-5%` grid under-sample), and cap `discretization_uncertainty_mm3` relative to `planned_volume_mm3` (or require explicit upper bound validation).

### `[P2-5]` `ivn/bridge.py:554-584`, `ivn/crown_tibase.py:1331-1361`, `ivn/graft_region.py:1189-1207`, `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py:569-599`, `slicer/ImplantVN/ImplantVNLib/logic/sinus_step.py:601-607` — Plain-ASCII F06 gray-value & PS3.15 tag gaps across all 5 modules
- **Detail:** Plain-ASCII identifiers `"xam_850"`, `"trung_binh_xam_850"`, `"gia_tri_anh_xam_850"`, `"gray_850"`, `"grey_850"` (note `ivn/phi_f06_guard.py:267` already blocks `gray_850`/`grey_850`!) and DICOM PS3.15 tag tokens `"OperatorsName-DrX"`, `"DeviceSerialNumber-99"` PASS ALL 5 modules (`bridge`, `crown_tibase`, `multi_implant_step`, `graft_region`, `sinus_step`).
- **Fix:** Consolidate all 5 duplicated regex validators onto `ivn/phi_f06_guard.py` and add Vietnamese/English gray-value (`(?:trungbinh|giatrianh)?xam[0-9]+`, `(?:gray|grey)[0-9]+`) plus missing PS3.15 tag names (`operatorsname`, `deviceserialnumber`).

---

## 5. Minor Findings (`P3`: 4)

1. **`[P3-1]` `ivn/bridge.py:520-530`, `ivn/crown_tibase.py:1297-1307`, `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py:535-545`:** Because `cleaned` is already NFKC-normalized (composing Vietnamese NFD `"Hàm dưới:"` into `"ớ"` which matches `\w`), including `\u0300-\u036f` in `(?<![\w\u0300-\u036f])[A-Za-z]:` lets a dangling combining accent bypass drive-relative tokens without slashes (`" \u0301C:secret"` and `"X\u0301C:secret"` PASS all 3 modules; paths with `/` or `\` remain blocked). *Fix:* use `(?<!\w)[A-Za-z]:` on NFKC-normalized `cleaned` (verified to pass both NFC & NFD `"Hàm dưới: răng 46"` / `"Vị trí: răng 36"` while blocking `" \u0301C:secret"`).
2. **`[P3-2]` `ivn/bridge.py:2755-2756`, `ivn/crown_tibase.py:3089-3092`:**
   - In `bridge.py:2755-2756`, `eps_a` and `eps_z` scale with `scale_y`/`scale_z` (`eps_a ≈ 3.57e-12`, `eps_z ≈ 4.27e-11` at `y=+1000` or `z=+1000`), snapping `area = 16 - 1e-12` and `modulus = 32/3 - 1e-12` to `PASS` along `y+1000`/`z+1000` (`x+1000` stays `FAIL`; `height = 4 - 1e-12` and `pontic_comp = 0.5 + 1e-12` stay `FAIL` on all axes).
   - In `crown_tibase.py:3089-3092`, for non-dyadic `chimney_radius_mm = 2.0, min_radial_wall_mm = 0.3` on an exact `r = 2.3` box (even at origin), `float(Fraction(2.3) - Fraction(2.0)) == 0.29999999999999982 < 0.3` produces a conservative false-FAIL (never fails open).
3. **`[P3-3]` `ivn/sinus_lift.py:1902-1905`:** When `rbh_status != "CERTIFIED"` (e.g. `"UNAVAILABLE"`) and `require_certified_rbh=False`, `_tenting_grid` checks `rbh_after_budget_mm` and `rbh_lower_bound_after_budget_mm` for `None`/finite float, but skips `residual_bone_height_mm` and `rbh_lower_bound_mm`, allowing `float("nan")` / `float("inf")` in those two fields.
4. **`[P3-4]` `ivn/case_store.py:364, 1271`:** `_OPAQUE_BINARY_VRS = frozenset({"OB", "OW", "UN"})` omits ImplicitVR `"OB or OW"` as well as `"OF"`/`"OD"` for nested binary elements inside opaque containers (low impact because the enclosing `_OPAQUE_CONTAINER_TAGS` entry already flags non-empty containers).
