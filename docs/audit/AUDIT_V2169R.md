VERDICT: FAIL

# Independent Opposite-Model Core P1 Re-Audit — `AUDIT-V2169R` (`V2-169 R2`)

- **Audited Commit SHA:** `b8987724` (`Carbon High`, `V2-169 R2`, branch `team/AUDIT-V2169`)
- **Main Base SHA:** `0ec9af4b`
- **Auditor:** Independent Opposite-Model Core P1 Re-Auditor — strictly read-only on codebase (`0` edits to `ivn/`, `slicer/`, `tests/`, `scripts/`, `outputs/`)
- **Finding Counts:** `P0: 0 | P1: 1 | P2: 1 | P3: 3`
- **Verdict Basis:** **`VERDICT: FAIL`** because **`P1 = 1 > 0`**. Ten of eleven `AUDIT_V2169.md` findings — including the blocking **`P1-1` (`XA-MATH-VERIF-MAIN P1-1`)** canal staircase continuity bypass, all 5 `P2` findings, and all 4 `P3` findings — are **CLOSED** and verified across both `.venv 3.14.6` and headless `PythonSlicer 3.9.10` (`real_lower`/`real_upper`). However, **`P1-2` is only partially closed**: Cyrillic/Greek confusables are now blocked, but **Unicode Latin Small Capitals (`U+1D00` `ᴀ`, `U+1D18` `ᴘ`, `U+1D1C` `ᴜ`, `U+1D04` `ᴄ`, `U+1D07` `ᴇ`, `U+1D0F` `ᴏ`) and Latin-Extended-B lookalikes (`U+019F` `Ɵ`)** bypass `ivn/bridge.py`, `ivn/crown_tibase.py`, and `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py` (as well as `ivn/phi_f06_guard.py`) and are emitted verbatim inside `bridge_and_tibase_biomechanics_summary` with `"phi_free": true`.

---

## 1. Dual-Runtime Verification, Main Compatibility & Static Gates

- **Main Merge Compatibility (`main @ 0ec9af4b`):**
  - `git merge-tree --write-tree main HEAD` → **`e029fd59b1c37f2e604c4d7664cb3c00579047ea` (`0` conflicts)**; `git diff --stat 0cb110ff..main -- ivn/crown_tibase.py ivn/bridge.py ivn/canal.py ivn/case_store.py ivn/sinus_lift.py` is empty (`0` overlapping edits on live `main`).
- **Static Gates (ALL PASS):**
  - `git diff --check main...HEAD` → clean (`0` whitespace/conflict issues).
  - `scripts/check_portability.py ivn slicer scripts` → `OK: 0 portability violations found.`
  - `scripts/check_windows_readiness.py ivn slicer scripts` → `Windows readiness: 276 files, 0 findings (advisory)`.
  - Python `3.9` AST (`ast.parse(..., feature_version=(3, 9))`) across all 10 modified Python files → `AST_39_OK 10`.
- **Pytest (`.venv` Python `3.14.6`, real `pydicom`, `IMPLANTVN_DEMO_BUNDLE_DIR=.../outputs/demo_bundles`, via `resource_guard.py --kind python --wait`):**
  - `tests/test_v2_169_astra_p1_canal_casestore_sinus_bridge_hotfix.py` (`-n 2`) → **`56 passed, 0 failed`** (`2.60s`; 8 `pydicom` `write_like_original` deprecation warnings).
  - 14-suite regression (`test_v2_169`, `test_v2_127`, `test_v2_120`, `test_v2_105`, `test_v2_103`, `test_v2_96`, `test_v2_91`, `contracts/test_wp01c_case_store`, `test_case_store_extra`, `test_canal`, `test_a1132_canal_prosthetic`, `test_crown_tibase`, `contracts/test_wp04b_sinus`, `contracts/test_wp11b_sinus_lift`) → **`924 passed, 1 skipped, 0 failed`** (`97.42s`).
- **Headless `PythonSlicer` (`3.9.10`, `ivn.__file__` strictly inside `AUDIT-V2169/ivn/__init__.py`):**
  - `real_lower` (`(450, 550, 550)`, `0.2 mm` iso, `80,080` real canal voxels): intact right (`41,448` vox) and left (`38,632` vox) canals **PASS** (`max_gap = 0.000 mm`); both sides **FAIL CLOSED** (`GeometryError`) under a `5 mm` cut.
  - `real_upper` (`(262, 394, 394)`, `0.35 mm` iso): sinus tenting QC + `sinus_and_graft_augmentation_summary` execute cleanly; `4.2 > 4.0` height mismatch **FAILS CLOSED** (`SinusLiftError`).
  - Key `V2-169 R2` probes on `PythonSlicer 3.9.10`: 5-island canal staircase (`BLOCKED`), Cyrillic `ScheduledProcedureSte\u0440ID-Q7` (`BLOCKED`), Ti-base `2.0 + 0.3 = 2.3` exact (`PASS`), bridge `y+1000` `16 - 1e-12` (`FAIL`), and Latin Small Capitals `ScheduledProcedureSte\u1d18ID-Q7` / `gia_tri_x\u1d00m_850` (**BYPASS, `phi_free=True`** — reproducing `P1-1`).
- **Verification Level:** Independent static gates + dual-runtime (`.venv 3.14.6` & `PythonSlicer 3.9.10`) synthetic/adversarial + `real_lower`/`real_upper` bundle probes; **not clinically validated**.

---

## 2. Replay Matrix for All 11 `AUDIT_V2169.md` Findings

| Prior ID | Target File(s) & Lines | Re-Audit Status | Verification Summary |
|---|---|---|---|
| **`P1-1`** (`XA-MATH-VERIF-MAIN P1-1`) | `ivn/canal.py:1043-1062, 1129-1148, 1252-1379` | **CLOSED** | 5-island `10 mm` drift (`sp=1.0` `corr=0.5`/`None`, `sp=0.5`/`gap=0`), tilted 0-hop 4-island (`10 mm`), certified-`CanalPath` 4-island (`7 mm` & `3.5 mm`), 12-island micro-step (`4.4 mm`), 6-island overlapping-`s` (`9.0 mm`), 8-island zigzag (`dz=0.6`), and `SE(3) 1000 mm` variants ALL fail closed (`GeometryError`). *(See `P3-1`.)* |
| **`P1-2`** | `ivn/bridge.py:605-692`, `ivn/crown_tibase.py:1382-1469`, `multi_implant_step.py:620-707` | **OPEN (PARTIAL — see `P1-1` below)** | Cyrillic/Greek (`\u0440`, `\u0430`, `\u03b1`) are now blocked with `0` echo, **but Latin Small Capitals (`\u1d18`, `\u1d00`, `\u1d1c`, `\u1d07`, `\u1d04`, `\u1d0f`) & Latin-Extended-B (`\u019f`) still bypass all 3 modules with `"phi_free": true`**. |
| **`P2-1`** | `ivn/case_store.py:383-409, 434-448, 657-696, 982-1000, 1434-1481` | **CLOSED** | `NaN`/`Infinity`/`-Infinity`/`1e400` rejected across consent, manifest, audit.log, and plan; corrupt UTF-8 wrapped as `CaseError` with `0` echo. |
| **`P2-2`** | `ivn/case_store.py:424-438, 799-805, 1463-1468` | **CLOSED** | Symlink `audit.log` rejected in `register_source` BEFORE writes (`victim.txt` unchanged, `raw/ios_lower` absent) and in `_append_audit`; symlink `case_dir` rejected in `load_case_plan`; symlink `.case_salt` rejected in `verify_integrity`. |
| **`P2-3`** | `ivn/case_store.py:363-376, 1249-1344` | **CLOSED** | Top-level `(0042,0011)` `EncapsulatedDocument` (`OB` & ImplicitVR), `(0042,0010)` `DocumentTitle`, non-container `VR=UN`, and deferred `>65 KB` unreadable non-pixel elements (`(0042,0011)` & arbitrary `OB`) ALL flagged with `0` PHI echo. |
| **`P2-4`** | `ivn/sinus_lift.py:1870-1877, 1930-1938, 2032-2046` | **CLOSED** | `elevation_height_mm` `4.2 > peak 4.0` and `4.0+1e-7` boundary straddles (both directions) fail closed (`SinusLiftError`); `discretization_uncertainty_mm3` capped at `<= 10%` of `planned_volume_mm3` (`500/500` and `10.1%` fail closed; `5%` passes). |
| **`P2-5`** | `bridge.py:560-597`, `crown_tibase.py:1337-1374`, `graft_region.py:1190-1213`, `multi_implant_step.py:575-612`, `sinus_step.py:602-621` | **CLOSED (ASCII)** | Plain-ASCII `xam_850`, `trung_binh_xam_850`, `gia_tri_anh_xam_850`, `gray_850`, `grey_850`, `OperatorsName-DrX`, `DeviceSerialNumber-99` blocked across all 5 modules (`0` echo). *(See `P1-1` & `P2-1` below.)* |
| **`P3-1`** | `bridge.py:522-537`, `crown_tibase.py:1299-1314`, `multi_implant_step.py:537-552` | **CLOSED** | `" \u0301C:secret"` and `"X\u0301C:secret"` blocked; NFC & NFD `"Hàm dưới: răng 46"` and `"Vị trí: răng 36"` PASS. *(See `P2-1` for `U+2236`/`U+A789` colons.)* |
| **`P3-2`** | `bridge.py:2766-2783`, `crown_tibase.py:3100-3125` | **CLOSED (ortho & 2.3)** | `16 - 1e-12` and `32/3 - 1e-12` FAIL on origin/`x+1000`/`y+1000`/`z+1000`; non-dyadic `2.0 + 0.3 = 2.3` Ti-base PASSES `60/60` and `2.3 - 1e-12` FAILS at origin (`60/60` FAIL at `-5e-12` across 3D `SE(3) 1000 mm`). *(See `P3-2` below.)* |
| **`P3-3`** | `ivn/sinus_lift.py:1908-1914` | **CLOSED** | `NaN`/`Inf`/`-Inf`/`-1.0`/`bool` in all 4 optional RBH fields rejected even when `rbh_status == "UNAVAILABLE"` and `require_certified_rbh=False`. |
| **`P3-4`** | `ivn/case_store.py:368, 1329` | **CLOSED** | `_OPAQUE_BINARY_VRS` now covers `"OB or OW"`, `"OF"`, `"OD"`, `"OL"`, `"OV"`. |

---

## 3. Blocking Findings (`P1`: 1)

### `[P1-1]` `ivn/bridge.py:605-611, 680-691`, `ivn/crown_tibase.py:1382-1388, 1457-1468`, `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py:620-626, 695-706` (also `ivn/phi_f06_guard.py:108-136, 345-350`) — Latin Small Capitals & Latin-Extended lookalikes bypass PHI/F06/path guards and emit verbatim with `"phi_free": true`

- **Root Cause:** `V2-169 R2` imported `_CONFUSABLE_MAP` and `_has_non_latin_script_letter` from `ivn/phi_f06_guard.py`, closing Cyrillic/Greek confusables. However, `_has_non_latin_script_letter` (`ivn/phi_f06_guard.py:345-350`) only checks `"LATIN" not in unicodedata.name(ch, "")`. Unicode **Latin Small Capitals** (`U+1D00` `ᴀ`, `U+1D04` `ᴄ`, `U+1D05` `ᴅ`, `U+1D07` `ᴇ`, `U+1D0D` `ᴍ`, `U+1D0F` `ᴏ`, `U+1D18` `ᴘ`, `U+1D1B` `ᴛ`, `U+1D1C` `ᴜ`, etc.) and **Latin-Extended-B / Phonetic** lookalikes (`U+019F` `Ɵ`, `U+0250` `ɐ`) all contain `"LATIN"` in their Unicode character names (e.g. `LATIN LETTER SMALL CAPITAL P`), are absent from `_CONFUSABLE_MAP`, are unchanged by `NFKC`/`NFD`, and are **silently stripped** by `compact = re.sub(r"[^A-Za-z0-9]+", "", ascii_folded).lower()`.
- **Security / Governance Impact:** A single Latin Small Capital substitution defeats every `P1-11`, `P2-31`, `P2-5`, `F06`, and drive-path guard across `bridge.py`, `crown_tibase.py`, and `multi_implant_step.py`, and `bridge_and_tibase_biomechanics_summary` serializes the raw payload verbatim while certifying **`"phi_free": true`**. (`ivn/graft_region.py` and `sinus_step.py` reject all of these via strict ASCII-only regex; `ivn/phi_f06_guard.py` itself is also vulnerable to the same payloads.)
- **Deterministic Repro (verified on BOTH `.venv 3.14.6` and `PythonSlicer 3.9.10`):**
  ```python
  import numpy as np
  from ivn.bridge import evaluate_bridge_connector_and_pontic_qc
  from ivn.crown_tibase import verify_tibase_axial_seating_and_chimney_clearance
  from ImplantVNLib.logic.multi_implant_step import bridge_and_tibase_biomechanics_summary

  bv = np.array([[0,0,-2],[10,0,-2],[10,4,-2],[0,4,-2],[0,0,2],[10,0,2],[10,4,2],[0,4,2]], dtype=float)
  bf = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5]], dtype=np.int64)
  cv = np.array([[-4,-4,0],[4,-4,0],[4,4,0],[-4,4,0],[-4,-4,8],[4,-4,8],[4,4,8],[-4,4,8]], dtype=float)
  for bad in (
      "ScheduledProcedureSte\u1d18ID-Q7",
      "PerformedProcedureSte\u1d18ID-Q7",
      "gia_tri_x\u1d00m_850",
      "độ x\u1d00m 850",
      "P\u1d00tientName-Nguyen",
      "B\u1d07nhNhan-Nguyen",
      "H\u1d1c_850",
      "Oper\u1d00torsName-DrX",
      "D\u1d07viceSerialNumber-99",
      "\u019fperatorsName",
      "\u1d04:secret",
  ):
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
- **Observed Result:** All 11 payloads pass `evaluate_bridge_connector_and_pontic_qc`, `verify_tibase_axial_seating_and_chimney_clearance`, and `bridge_and_tibase_biomechanics_summary` verbatim with **`"phi_free": true`**.
- **Required Fix:** Every ASCII and Vietnamese letter (`a-z`, `A-Z`, all precomposed/decomposed Vietnamese vowels, and `đ`/`Đ` — all 134 Vietnamese letters verified `0` leftovers) decomposes strictly to ASCII `[A-Za-z]` after `NFKC` → `NFD` → strip `Mn` → `đ/Đ -> d/D`. Reject ANY remaining letter in `ascii_folded` with `unicodedata.category(ch).startswith("L") and not ch.isascii()` (in addition to extending `_CONFUSABLE_MAP` for Latin Small Capitals in `ivn/phi_f06_guard.py` and checking before returning in `bridge.py`, `crown_tibase.py`, and `multi_implant_step.py`).

---

## 4. Non-Blocking Findings (`P2`: 1)

### `[P2-1]` `ivn/bridge.py:605-635, 680-683`, `ivn/crown_tibase.py:1382-1412, 1457-1460`, `slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py:620-650, 695-698` — Non-ASCII decimal digits (`Nd`) & Unicode colon lookalikes bypass F06 numeric, DICOM tag, `bn<digits>`, and drive-path checks

- **Detail:** `NFKC` does not fold non-ASCII decimal digits (`Nd`, e.g., Arabic-Indic `U+0660..U+0669`) to ASCII `0..9`, `_has_non_latin_script_letter` ignores `Nd`, and `re.sub(r"[^A-Za-z0-9]+", "", ascii_folded)` strips them. Consequently, ASCII-digit-anchored F06/PHI patterns fail to match, and Unicode colon lookalikes `U+2236` (`∶`, `RATIO`) / `U+A789` (`꞉`, `MODIFIER LETTER COLON`) bypass drive-path regexes.
- **Repro:** Passing `"xam_\u0668\u0665\u0660"`, `"gray_\u0668\u0665\u0660"`, `"grey_\u0668\u0665\u0660"`, `"D\u0662_site"`, `"density_\u0668\u0665\u0660"`, `"bn\u0661\u0662\u0663\u0664"`, `"0010,\u0660\u0660\u0661\u0660"`, `"C\u2236secret"`, or `"C\ua789secret"` into `evaluate_bridge_connector_and_pontic_qc`, `verify_tibase_axial_seating_and_chimney_clearance`, and `bridge_and_tibase_biomechanics_summary` ALL **BYPASS** and emit verbatim with `"phi_free": true`.
- **Fix:** Reject any non-ASCII decimal digit (`unicodedata.category(ch) == "Nd" and not ch.isascii()`) on clinical identifiers (and fold Unicode digits/colon lookalikes `\u2236`, `\ua789`, `\ufe55`, `\uff1a` during normalization).

---

## 5. Minor Findings (`P3`: 3)

1. **`[P3-1]` `ivn/canal.py:1264-1283`:**
   - When `path=None`, a symmetric 2-component mirror U-arch (`s=36..45` at `z=1`, vertical wall at `s=45` up to `z=11`, `2 mm` gap at `s=48`, symmetric mirror back to `z=1`) has equal component centroids/medians and `0` hop jump at `z=11` while intra-component station checks (`line 1267`) use `_min_transverse_dist_2d == 0.0`, returning `PASS` (`gap=1.0 mm`) even with `corridor_mm=0.5` (closed when a certified `CanalPath` is passed).
   - Conversely, `_max_pairwise_dist(comp_means) > tol_trans` (`line 1274`) compares full-component centroids regardless of arc length: a naturally sloping synthetic canal dropping `8 mm` in Z over `26 mm` arc length with a single `1 mm` segmentation gap (`0.8 mm` hop) fails closed (`canal_terminal`, safe/conservative; `real_lower` intact bilateral canals PASS `0.000 mm`).
2. **`[P3-2]` `ivn/bridge.py:2776-2782`, `ivn/crown_tibase.py:3104-3107`:** Orthogonal `+1000 mm` axes now FAIL `100%` for `16 - 1e-12` and `32/3 - 1e-12`, exact boundaries (including non-dyadic `2.0 + 0.3 = 2.3`) PASS `60/60`, and `-5e-12` FAILS `60/60` across 60 random 3D `SE(3) 1000 mm` poses. Under combined 3-axis `+-1000 mm` rotations, `scale_y`/`scale_z`/`scale_radial` reach `~1732..2449`, making `eps_a <= 1.77e-12`, `eps_z <= 1.78e-12`, and `eps_rad <= 1.15e-12`, so a `-1e-12` sub-threshold perturbation (at the IEEE-754 float64 coordinate quantization floor for `1000 mm`) snaps to `PASS` on `29/60` (`area`), `17/60` (`modulus`), and `5/60` (`wall`) 3D poses.
3. **`[P3-3]` `tests/test_v2_169_astra_p1_canal_casestore_sinus_bridge_hotfix.py`:** Eight `save_as(..., write_like_original=...)` calls emit `pydicom` `DeprecationWarning` under `pydicom 3.x` (recommend migrating to `enforce_file_format=True`).
