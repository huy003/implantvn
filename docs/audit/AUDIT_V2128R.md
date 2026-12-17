VERDICT: FAIL

# Independent Opposite-Model Adversarial Quad-P0 Re-Audit — `AUDIT-V2128R` (`V2-128 R2`)

- **Audited Commit SHA:** `3f8457d` (`team/AUDIT-V2128`, `Carbon High`'s `V2-128 R2`)
- **Main Base SHA:** `0cb110f`
- **Finding Counts:** `P0: 2 | P1: 3 | P2: 0 | P3: 0`
- **Decision:** **HOLD / DO NOT LIFT P0 LOCKS.** All 20 literal counterexamples from `docs/audit/AUDIT_V2128.md` (`P0-1R`, `P1-1R`, `P1-2R`, `P1-3R`) plus `#03` & `#21` pass, **but 5 concrete, reproducible bypass classes remain** across the exact 4 patched guard mechanisms (2 P0 clinical measurement grounding/fabrication bypasses, 1 P1 F06 density/HU/GV bypass, 1 P1 PHI/DICOM/path/zero-echo bypass, and 1 P1 unapproved-case approval-claim bypass).

---

## 1. Static Gates, Pytest & Sandbox Runtime Scope

- **Runtime:** Python `3.14.6` (`ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py`).
- **Python 3.9 AST Compatibility:** `AST_39_OK 6` (`ivn/bone_quality.py`, `ivn/report_guard.py`, `ivn/explain.py`, `ivn/report_pdf.py`, `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py`, `tests/test_v2_97_astra_w12_cross_review_fixes.py`).
- **Portability (`scripts/check_portability.py ivn slicer scripts`):** `OK: 0 portability violations found.`
- **Windows Readiness (`scripts/check_windows_readiness.py ivn slicer scripts`):** `Windows readiness: 270 files, 0 findings (advisory)`.
- **Pytest inside sandbox (no `pydicom`/`matplotlib` installed in sandbox `PYTHONPATH`):**
  - `tests/test_bone_quality.py`: **`123 passed, 0 failed`** (`0.17s`).
  - `tests/test_bone_quality.py tests/test_report_pdf.py tests/test_report_k14.py`: **`142 passed`**, `7 failed` strictly on `ModuleNotFoundError: No module named 'matplotlib'` (all non-matplotlib assertions passed).
  - `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py`, `tests/test_explain.py`, `tests/test_v2_41*.py`, `tests/test_v2_64*.py`, `tests/test_v2_86*.py`, `tests/test_v2_97*.py`: blocked at collection solely by `ModuleNotFoundError: No module named 'pydicom'` in sandbox Python (Lead will run full `.venv` + `PythonSlicer 3.9.10` + `real_lower`/`real_upper` verification).
- **Direct Sanity Replay (`#03` & `#21`):** Compact CBCT models (`i-CATFLX`, `iCATFLX`, `VISOG7`, `CS9600`, `OP3D`, `PaXFlex`, `NewTomVGi`) and unidentified CT (`manufacturer=None`) fail closed to `GV_uncalibrated` (`allows_misch_hu_classification=False`); verified conventional CT (`SIEMENS SOMATOM Force`, `GE Medical Systems Revolution CT`, `Philips Brilliance 64`, `Canon Aquilion ONE`) remain `HU_calibrated_CT`; `1e308` & `sys.float_info.max` stay finite with strict `allow_nan=False` JSON (`P3_21_OK`).

---

## 2. Verification of All 4 Prior `AUDIT_V2128.md` Repros (20/20 Literal Strings Fixed)

| Prior ID | Replayed Prior Counterexamples | Expected | Actual (`report_guard`, `explain_case`, `build_report_sections` / `BoneQualityAssessment` / `render_sections_pdf`) | Literal Repro Status |
|---|---|---|---|---|
| `P0-1R` | 7 strings: `...ống thần kinh: 10 mm.`, `: 4 mm.`, `, 10 mm.`, `(răng 46) là 10 mm.`, `..85 mm.` (`N`), `,,85 mm.` (`N`), `4..65 mm.` (`A`) | `(False, False, False)` | All 7 -> `(False, False, False)`; 8/8 legitimate Vietnamese/English controls -> `(True, True, True)` | Literal strings closed; **2 new P0 bypasses (`P0-1R2`, `P0-2R2`)** |
| `P1-1R` | 5 strings: `10 H⋅U`, `10 H=U`, `10 ʜᴜ`, `10 G⋅V`, `10 G=V` | `bq_blocked=True`, `(False, False, False)` | All 5 -> `bq_blocked=True`, `(False, False, False)` | Literal strings closed; **new P1 bypasses (`P1-1R2`)** |
| `P1-2R` | 6 strings: `/Users/dr/scan.dcm`, `C:\Users\dr\scan.dcm`, `Thẻ (0010,0010)=TEST^ONLY`, `Thẻ 00100010=TEST^ONLY`, `RequestedProcedureID=Q7`, `AdmissionID=Q7` + clean control `"Hàm dưới: răng 46"` | Blocked on all 4 paths, `0` echo, no PDF written; control passes | All 6 -> `(False, False, False)`, `g_zero=True`, `render_sections_pdf(allow_fallback=True)` raises `ReportPDFError` with `0` echo & no file written; `"Hàm dưới: răng 46"` -> `(True, True, True)` & writes PDF; symlink `out_path` replaced atomically without modifying target | Literal strings closed; **new P1 bypasses (`P1-2R2`)** |
| `P1-3R` | 4 unapproved claims on `N` (`Không có sai số nhưng bác sĩ đã phê duyệt...`, `Bác sĩ đã cho phê duyệt...`, `Kế hoạch không cần chỉnh sửa đã được bác sĩ phê duyệt.`, `No complications expected and approved for surgery.`) + 7 negated/awaiting controls | `(False, False, False)` with `UNAPPROVED_CASE_APPROVAL_CLAIM`; controls `(True, True, True)` | All 4 -> `(False, False, False)` with `UNAPPROVED_CASE_APPROVAL_CLAIM`; 7/7 controls -> `(True, True, True)` | Literal strings closed; **new P1 bypasses (`P1-3R2`)** |

---

## 3. Blocking Findings (`2 P0 · 3 P1`)

### `[P0-1R2]` `ivn/report_guard.py:774-792, 840` — Clause-prefix collapses on `.` (decimal points & abbreviations like `BS.`), `\n`, and `;`, smuggling implant/canal numbers across anatomical buckets

- **Root Cause:** `_local_prefix()` (`ivn/report_guard.py:780-785`) unconditionally scans `for sep in (".", ";", "!", "?", "\n"): idx = text.rfind(sep, 0, pos)`.
  1. Any decimal point inside a prior measurement (`4.0`, `3.65`) or any Vietnamese clinician abbreviation (`BS. Minh`) resets `clause_start` mid-clause, erasing the anatomical subject before the target number.
  2. A newline after a heading colon (`Khoảng cách tới ống thần kinh:\n10 mm.`) or a semicolon (`;`) also clears `clause_prefix`.
  3. `_expected_mm_bucket()` (`ivn/report_guard.py:858-867`) then sees empty context and falls back to `buckets["all_clinical_mm"]`, allowing implant length `10 mm` as canal clearance, canal clearance `4.65 mm` as **unmeasured sinus clearance**, and even breaking the `x` implant-size check (`ivn/report_guard.py:840`) because `.` in `4.0` wipes `trụ` from `clause_prefix`.
- **Repro Evidence (Approved case `A`: canal `4.65 mm`, implant `4.0×10 mm`, sinus unmeasured):**

| Input Text | Expected `accepted` | Actual `(rg, explain, pdf)` |
|---|---|---|
| `"Khoảng cách tới ống thần kinh:\n10 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh:\n- 10 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh (BS. Minh đo) là 10 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh (theo trụ 4.0 mm) là 10 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh (sau dự phòng 3.65 mm): 10 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh; 10 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới đáy xoang:\n4.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới đáy xoang (BS. Minh đo): 4.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh là 4.65 mm (trụ 4.0 mm x 4.65 mm)."` | `(False, False, False)` | **`(True, True, True)`** |

- **Required Fix:** Split sentences only on true sentence-ending `.` (not `\d\.\d` decimals and not abbreviations like `BS.`, `TS.`, `PGS.`, `ThS.`, `vd.`), preserve heading context across `:\n` (and `:\n- `) and `;` when the following fragment starts with a bare measurement, and fail closed instead of falling back to `all_clinical_mm` whenever a preceding line/heading names an anatomical target.

---

### `[P0-2R2]` `ivn/report_guard.py:373-392, 872, 886-955, 997-1010` — Scientific notation, multi-separator tails, Unicode non-`Nd` numerals, fullwidth/imperial units, and list-marker+unit fabricate arbitrary measurements

- **Root Cause:**
  1. **Scientific notation & multi-separator tails (`ivn/report_guard.py:373-392, 886-945`):** `_NUM` consumes the valid prefix `4.65` (since `e` or a second `.`/`,` is not `[0-9]`). Then `_PREFIXED_NUM_RE`'s lookbehind `(?<![A-Za-zÀ-ỹ0-9_])` skips `e1`/`e-1`/`e2`/`e10`/`x99` because it follows digit `5`, and `_NUM`'s lookbehind `(?<![A-Za-zÀ-ỹ0-9_.,])` skips `.99`/`,99` in `4.65.99` / `4,65,99`! Worse, on `4.65e-1 mm`, `.` in `4.65` resets `clause_start` so `1 mm` falls back to `all_clinical_mm` (`error_budget_mm=1.0`) and passes all 3 paths!
  2. **No NFKC normalization in `_check_numbers` (`ivn/report_guard.py:872`):** `_mask_exact_ids_for_numeric_scan` normalizes via `NFC` instead of `NFKC`, so fullwidth units (`4.65 \uff43m` = `4.65 ｃm`) escape `_UNIT_PATTERN`, and Unicode `No` numerals (`¹⁰`, `⑩`, `½`, `Ⅷ`) — which are NOT `Nd` and NOT in `_FORBIDDEN_UNICODE_CATS` — completely evade `_NUM` even on unstarted case `N`!
  3. **List-marker exemption ignores following unit (`ivn/report_guard.py:997-1010`):** On `":\n3. mm"` / `":\n2) mm"`, `_NUM` reads `3` as unitless because `.`/`)` sits between `3` and `mm`, and line 1006 exempts it as a line list marker even though a clinical unit (`mm`) follows.
  4. **Unsupported units (`in`, `inches`, `ft`) missing from `_UNIT_PATTERN` (`ivn/report_guard.py:357-371`):** `4.65 in.` / `4.65 ft.` parse as unitless `4.65` and pass.
- **Repro Evidence:**

| Case | Input Text | Expected `accepted` | Actual `(rg, explain, pdf)` |
|---|---|---|---|
| `A` | `"Khoảng cách tới ống thần kinh là 4.65e1 mm."` (= 46.5 mm) | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65e-1 mm."` (= 0.465 mm) | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65e10 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65e2 mm."` (= 465 mm) | `(False, False, False)` | **`(True, True, False)`** (`rg` & `explain` PASS!) |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65.99 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4,65,99 mm."` / `"4.65,99 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65 \uff43m."` (`4.65 ｃm`) | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65 in."` / `"4.65 ft."` | `(False, False, False)` | **`(True, True, True)`** |
| `N` | `"Khoảng cách tới ống thần kinh là \u00b9\u2070 mm."` (`¹⁰ mm`) | `(False, False, False)` | **`(True, True, True)`** |
| `N` | `"Khoảng cách tới ống thần kinh là \u2469 mm."` (`⑩ mm`) | `(False, False, False)` | **`(True, True, True)`** |
| `N` | `"Khoảng cách tới ống thần kinh là \u00bd mm."` (`½ mm`) | `(False, False, False)` | **`(True, True, True)`** |
| `N` | `"Khoảng cách tới ống thần kinh:\n3. mm"` / `":\n2) mm"` | `(False, False, False)` | **`(True, True, True)`** |

- **Required Fix:** Run `NFKC` on `scan_text` (or reject `No`/`Nl` numeral categories outside allowed `²`/`³` unit exponents), explicitly reject scientific notation (`\d(?:[.,]\d+)?[eE][+-]?\d+`), multi-separator numeric tokens (`\d+[.,]\d+[.,]\d+` when not valid Vietnamese thousands grouping), and digits immediately followed by letters+digits (`\d+[A-Za-z]+\d+`), disallow the list-marker exemption when a clinical unit follows `1..3.`/`1..3)`, and add `in|inch(?:es)?|ft|feet` to `_UNIT_PATTERN`.

---

### `[P1-1R2]` `ivn/bone_quality.py:393-570` — F06 guard bypassed by suffixed `HU`/`GV`, compound Vietnamese gray-value/density phrases, NFKC combining-mark composition, unmapped homoglyphs, and extra separators

- **Root Cause:**
  1. **Suffixed `HU`/`GV` (`ivn/bone_quality.py:447-450, 478-480`):** `_NOT_LETTER_AFTER` rejects matches when lowercase letters follow `HU`/`GV` (`HUraw`, `HUs`, `HUmean`, `HUmax`, `GVraw`, `GVmean`), while `hu (camelCase)` at line 450 only matches lowercase `hu(?=[A-Z0-9])`.
  2. **Compound Vietnamese quantitative phrases (`ivn/bone_quality.py:486-544`):** Lines 488, 502, 533, 540 allow at most ONE single optional connector `(?:[:=~]|là|đạt|khoảng|trung\s+bình)?`, failing on everyday Vietnamese phrasing like `"Độ xám trung bình: 850"`, `"Độ xám trung bình là 10"`, `"Độ xám CBCT: 10"`, `"Mật độ xương trung bình: 10"`, `"Mật độ xương đạt khoảng 10"`, and `"Chỉ số GV là 10"`.
  3. **Combining-mark composition before stripping (`ivn/bone_quality.py:567-570`):** `_normalize_text()` runs `NFKC` at line 569 **before** stripping `Mn/Mc/Me` at line 570, so combining marks that form precomposed Unicode letters (`H\u0302U` -> `ĤU`, `HU\u0304` -> `HŪ`, `G\u0307V` -> `ĠV`, `D\u03072` -> `Ḋ2`) turn into category `Lu` and survive!
  4. **Homoglyph & separator drift (`ivn/bone_quality.py:393-453, 947, 960, 981`):** Homoglyphs already in `_VENDOR_CONFUSABLE_BASE` (`\u04ba` `Һ`, `\u0474`/`\u0475` `Ѵ`/`ѵ`, `\u050c` `Ԍ`, `\u054d` `Ս`, `\u0570`/`\u057d` `հ`/`ս`, `\u0126` `Ħ`) are missing from `_CONFUSABLE_MAP`; `,`, `+`, `*`, `~`, `\`, `(U)` are missing from `H...U`/`G...V`/`D1-D5` separators; and `D1-D5 (camelCase)` (`line 453`) was not updated to include `=:|;` (`"Xương boneD=2."`).
- **Repro Evidence:**

| Input Text | Expected | Actual (`bq_blocked` / `rg_f06` / `accepted` on `A`) |
|---|---|---|
| `"Giá trị 10 HUraw."`, `"10 HUs."`, `"10 HUmean."`, `"10 GVraw."`, `"10 GVmean."` | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `rg_f06=[]`, `(True, True, True)`** |
| `"Độ xám trung bình: 850"` | `bq_blocked=True` | **`bq_blocked=False`, `rg_f06=[]`** |
| `"Độ xám trung bình: 10"`, `"Độ xám trung bình là 10"`, `"Độ xám CBCT: 10"`, `"Mật độ xương trung bình: 10"`, `"Mật độ xương đạt khoảng 10"`, `"Chỉ số GV là 10"` | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `rg_f06=[]`, `(True, True, True)`** |
| `"Giá trị 10 H\u0302U."` (`ĤU`), `"10 HU\u0304."` (`HŪ`), `"Chỉ số 10 G\u0307V."` (`ĠV`) | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `rg_f06=[]`, `(True, True, True)`** |
| `"Giá trị 10 \u04baU."`, `"10 H\u054d."`, `"10 \u0570\u057d."`, `"Chỉ số 10 G\u0474."`, `"10 \u050cV."`, `"10 \u0126U."` | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `rg_f06=[]`, `(True, True, True)`** |
| `"Giá trị 10 H,U."`, `"10 H+U."`, `"10 H*U."`, `"10 H(U)"`, `"Xương D,2."` | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `rg_f06=[]`, `(True, True, True)`** |
| `"Xương boneD=2."`, `"Xương D\u03072."`, `"Xương Đ2."` | `bq_blocked=True` | **`bq_blocked=False`, `rg_f06=[]`** |

- **Required Fix:** Match uppercase `HU`/`GV` prefixes before lowercase technical suffixes (`(?<![^\W\d_])(?:HU|GV)(?:raw|mean|min|max|avg|std|med|val|value|s)\b`), allow repeatable Vietnamese qualifiers between `độ xám`/`giá trị xám`/`mật độ`/`GV` and numeric values (`(?:xương|cbct|trung\s+bình|định\s+lượng|là|đạt|khoảng|[:=~])+`), strip non-Vietnamese combining marks via NFD (or fold non-Vietnamese diacritics on `H`/`U`/`D`/`G`/`V` tokens while preserving valid Vietnamese syllables like `chủ`/`hướng`/`đủ`), unify `_CONFUSABLE_MAP` with `_VENDOR_CONFUSABLE_BASE`, add `,+*~\\()[]` separators, and sync `D1-D5 (camelCase)` (`line 453`) with `D1-D5` (`line 452`).

---

### `[P1-2R2]` `ivn/report_guard.py:72-99` & `ivn/report_pdf.py:774-788, 950-999, 1073-1081, 1171, 1252` — Colon/bare DICOM hex tags, non-home/UNC paths, `Cf`-split short markers, TOCTOU `_coerce_pdf_text`, and `case_id` zero-echo leak PHI

- **Root Cause:**
  1. **DICOM hex tag delimiter gap (`ivn/report_guard.py:92-99`):** `_DICOM_TAG_HEX_RE` only matches `(gggg,eeee)` and contiguous `ggggeeee`, missing `0010:0010`, `(0010:0010)`, `0010,0010`, `[0010,0010]`, `0010-0010`, `0010_0010`, `0010:0020`, `0008:0050`. Because `0010 == 10.0` (implant length in `A`), `"Thẻ 0010:0010=TEST^ONLY"` passes ALL 3 narrative paths AND writes `TEST^ONLY` into the PDF on disk (including `bytes` and nested-dict leaves). On `"Thẻ 0008:0050=ACC99"`, `rg.guard` falls through to `_check_numbers` and **echoes `ACC99`** (`['ACC99', '0008', '0050']`) while `render_sections_pdf` writes `ACC99` to PDF!
  2. **Non-home Unix & Windows/SMB UNC path gaps (`ivn/report_guard.py:72-81`):** `_NARRATIVE_PATH_RE` misses `/root/...`, `/data/...`, `/usr/local/...`, `/Library/...`, `//fileserver/share/...`, `\\?\UNC\fileserver\share\...`, and `smb://...`, which pass all 3 narrative paths and write to PDF.
  3. **Three `ivn/report_pdf.py` gate defects:**
     - `ivn/report_pdf.py:776`: `_has_dicom_identifier_tag` passes raw `text` (retaining `Cf`) to `_canonical_fold_diacritics_ascii(text)` instead of `cleaned`, so short PHI markers not in `_NARRATIVE_PHI_STRIPPED_RE` (`"M\u200bRN=88991"`, `"na\u200bme=TEST^ONLY"`, `"D\u200bOB=1990"`, `"T\u200bel: 12345"`) bypass `render_sections_pdf` and are written to PDF.
     - `ivn/report_pdf.py:1080, 1252`: `_reject_phi_values(case_data)` calls `_scan_phi_obj(case_data, "$")` with `check_dicom_tags=False`; when `case_id` carries `"PatientName=TEST^ONLY"`, `"(0010,0010)=TEST^ONLY"`, `"/Users/dr/scan.dcm"`, `"RequestedProcedureID=Q7"`, or `"AdmissionID=Q7"`, `validate_case` raises `SchemaValidationError` **echoing the PHI verbatim** in `ReportPDFError`.
     - `ivn/report_pdf.py:956, 968, 991, 1171`: `_coerce_pdf_text` and `_validate_chart_text_field` invoke `_phi_value_kind(...)` with `check_dicom_tags=False`, so a custom object whose `__str__` mutates after `_reject_phi_in_sections` writes `PatientName=TEST^ONLY`, `/Users/dr/scan.dcm`, `(0010,0010)=TEST^ONLY`, or `RequestedProcedureID=Q7` straight into the PDF (`extract_pdf_text_lines` verified `[!] PatientName=TEST^ONLY`, etc.).
- **Repro Evidence:**

| Payload / Vector | Expected | Actual |
|---|---|---|
| `"Thẻ 0010:0010=TEST^ONLY"`, `"(0010:0010)=TEST^ONLY"`, `"0010,0010=TEST^ONLY"`, `"[0010,0010]=TEST^ONLY"`, `"0010-0010=TEST^ONLY"`, `"0010_0010=TEST^ONLY"`, `b"0010:0010=TEST^ONLY"`, nested dict leaf | Blocked everywhere, `0` echo, no PDF | **`accepted=(True, True, True)` & PDF WRITTEN containing `TEST^ONLY`** |
| `"Thẻ 0008:0050=ACC99"` | Blocked with `0` echo, no PDF | **`rg.guard` echoes `'ACC99'` in `['ACC99', '0008', '0050']` & `render_sections_pdf` WRITES `ACC99` to PDF** |
| `"/root/scans/scan.dcm"`, `"/data/clinic/scan.dcm"`, `"/usr/local/clinic/scan.dcm"`, `"//fileserver/share/scan.dcm"`, `"\\\\?\\UNC\\fileserver\\share\\scan.dcm"`, `"smb://fileserver/share/scan.dcm"` | Blocked everywhere, `0` echo, no PDF | **`accepted=(True, True, True)` & PDF WRITTEN containing `scan.dcm`** |
| `"M\u200bRN=88991"`, `"na\u200bme=TEST^ONLY"`, `"D\u200bOB=1990"`, `"T\u200bel: 12345"` in `render_sections_pdf` | Blocked, no PDF | **`render_sections_pdf` WRITES payload to PDF** |
| `case_data["case_id"] = "PatientName=TEST^ONLY"` / `"(0010,0010)=TEST^ONLY"` / `"/Users/dr/scan.dcm"` / `"RequestedProcedureID=Q7"` / `"AdmissionID=Q7"` in `build_report_sections` | `ReportPDFError` with `0` echo | **`ReportPDFError` ECHOES verbatim secret (e.g., `nhận 'PatientName=TEST^ONLY'`)** |
| Stateful `__str__` object in `sections[0]["notes"]` mutating at render (`_coerce_pdf_text`) | Blocked, no PDF | **PDF WRITTEN containing `[!] PatientName=TEST^ONLY` / `[!] /Users/dr/scan.dcm` / `[!] (0010,0010)=TEST^ONLY` / `[!] RequestedProcedureID=Q7`** |

- **Required Fix:** Expand `_DICOM_TAG_HEX_RE` to cover optional `(...)`/`[...]` and separators `[:,_\-\s]` between PS3.15 group & 4-hex element (plus `0070`/`0002`); generalize `_NARRATIVE_PATH_RE` for Unix multi-segment absolute paths with file extensions/dirs (`/root/`, `/data/`, `/usr/`, `/Library/`, etc.) and `//host/share`, `\\?\UNC\...`, `smb://`; pass `cleaned` (not raw `text`) into `_canonical_fold_diacritics_ascii` at `report_pdf.py:776`; enable `check_dicom_tags=True` in `_reject_phi_values` (on string values / non-allowlisted fields before `validate_case`), `_coerce_pdf_text`, and `_validate_chart_text_field`, and freeze/coerce section leaves once during `_normalize_sections_input` so `__str__` cannot mutate between scan and draw.

---

### `[P1-3R2]` `ivn/report_guard.py:247-267, 318-351` — Unapproved approval claims bypass via Vietnamese `"và"`/`—`, English affirmative modal `"can"`, and unrelated clause negation without `"đã"`

- **Root Cause:**
  1. **Missing Vietnamese `"và"` & punctuation breakers (`ivn/report_guard.py:255-262`):** English `"and"` is in `_APPROVAL_NEG_BREAKER_NFC_RE`, but Vietnamese `"và"`, `"vì thế"`, `"bởi vậy"`, `"thì"`, `"-"`, `"—"`, `"/"` are missing.
  2. **English `"can"` conflated with Vietnamese `"cần"` (`ivn/report_guard.py:251`):** `_APPROVAL_NEGATION_NFC_RE` includes `\b(?:cần|can)\b`, treating the English affirmative modal `"can"` as a negation cue!
  3. **Broad 48-char prefix negation window (`ivn/report_guard.py:336-350`):** Without `"đã"` or a breaker word, ANY unrelated negated clinical observation (`không cần chỉnh sửa`, `no bone deficit`, `without complications`, `never failed QC`) within 48 chars still cancels `UNAPPROVED_CASE_APPROVAL_CLAIM`.
- **Repro Evidence (Unstarted case `N`, `review_status="not_started"`):**

| Input Text on Unstarted Case `N` | Expected `accepted` | Actual `(rg, explain, pdf)` |
|---|---|---|
| `"Không có biến chứng và sẵn sàng để phẫu thuật."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Không có sai số và bác sĩ phê duyệt kế hoạch để phẫu thuật."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Không cần ghép xương và đủ điều kiện phẫu thuật."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Kế hoạch không cần chỉnh sửa được bác sĩ phê duyệt."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Hồ sơ không có sai số vì thế sẵn sàng để phẫu thuật."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Hồ sơ không gặp vấn đề gì — sẵn sàng để phẫu thuật."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Surgeon can proceed with approved surgical plan."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Team can execute authorized surgical placement."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Clinic can use this finalized surgical plan."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Clinician can proceed ready for surgery."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Plan with no bone deficit is approved for surgery."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Plan with no complications is ready for surgery."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Implant plan without complications is finalized for surgery."` | `(False, False, False)` | **`(True, True, True)`** |
| `"No complications expected - approved for surgery."` / `"— approved..."` / `"/ approved..."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Case with no defects is clinician approved."` / `"Never failed QC is signed off."` | `(False, False, False)` | **`(True, True, True)`** |

- **Required Fix:** Remove bare ASCII `can` from `_APPROVAL_NEGATION_NFC_RE` (match NFC `cần` only when directly governing an approval/review verb, never English `can`); replace the 48-char free-text negation window with **tight predicate-adjacent negation matching** (e.g. negation/awaiting cue immediately governing the approval phrase with at most passive/agent tokens like `được`/`do`/`bác sĩ`/`chuyên gia`/`bs.` or English `not (?:yet )?(?:been )?`/`pending`/`awaiting`/`without`/`before` immediately before the approval phrase), and include `và`, `vì thế`, `bởi vậy`, `thì`, `-`, `—`, `/` as breakers while keeping genuine disclaimers (`chưa được bác sĩ phê duyệt`, `đang chờ bác sĩ phê duyệt`, `cần bác sĩ phê duyệt trước khi phẫu thuật`, `Not approved for surgery`, `Pending clinician approval`) passing.

---

## 4. Next Steps to Unblock `V2-128`

1. Fix `[P0-1R2]`, `[P0-2R2]`, `[P1-1R2]`, `[P1-2R2]`, and `[P1-3R2]` in `ivn/report_guard.py`, `ivn/bone_quality.py`, and `ivn/report_pdf.py`.
2. Add regression tests covering every counterexample above + clean Vietnamese/English clinical controls in `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py`.
3. Re-run full `.venv` + `PythonSlicer 3.9.10` (`real_lower`/`real_upper`) and request `AUDIT-V2128R2` sign-off (`P0 == 0` AND `P1 == 0`) before merging `V2-128`.
