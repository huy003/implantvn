VERDICT: FAIL

# Independent Opposite-Model Adversarial Quad-P0 Re-Audit — `AUDIT-V2128R2` (`V2-128 R3`)

- **Audited Commit SHA:** `ecba9aa0` (`team/AUDIT-V2128`, `gultra2 Carbon High`'s `V2-128 R3`)
- **Main Base SHA:** `9bbd2f86`
- **Finding Counts:** `P0: 2 | P1: 3 | P2: 1 | P3: 0`
- **Decision:** **HOLD / DO NOT LIFT P0 LOCKS.** Every literal counterexample from `docs/audit/AUDIT_V2128R.md` (`9/9` `P0-1R2`, `15/15` `P0-2R2`, `29/29` `P1-1R2`, `17/17` + `5/5` `case_id` + `4/4` 2-call TOCTOU `P1-2R2`, `18/18` `P1-3R2`) plus `#03`, `#21`, and TOCTOU mutating `__str__` / custom `Mapping` render checks are closed, **but 5 blocking residual bypass classes (`2 P0 · 3 P1`) and 1 false-positive regression/P2 remain** across the exact 4 patched guard mechanisms.

---

## 1. Static Gates, Pytest & Sandbox Runtime Scope

- **Runtime:** Python `3.14.6` (`ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py`).
- **Python 3.9 AST Compatibility (`ast.parse(..., feature_version=(3, 9))`):** `AST_39_OK` across all 6 audited files (`ivn/bone_quality.py`, `ivn/report_guard.py`, `ivn/report_pdf.py`, `ivn/explain.py`, `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py`, `tests/test_v2_97_astra_w12_cross_review_fixes.py`).
- **Portability (`python3 scripts/check_portability.py ivn slicer scripts`):** `OK: 0 portability violations found.`
- **Windows Readiness (`python3 scripts/check_windows_readiness.py ivn slicer scripts`):** `Windows readiness: 270 files, 0 findings (advisory)` (note: script does not accept `--strict`).
- **Pytest inside sandbox (no `pydicom` installed in sandbox Python):**
  - `PYTHONPATH=".:slicer/ImplantVN" python3 -m pytest -q tests/test_bone_quality.py tests/test_core.py`: **`129 passed, 0 failed`** (`0.18s`).
  - `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py` and `tests/test_explain.py`: blocked at collection solely by `ModuleNotFoundError: No module named 'pydicom'` in sandbox Python (Lead already verified all 9 suites `533 passed, 0 failed` on `.venv 3.14.6` + `PythonSlicer 3.9.10` `real_lower`/`real_upper` at `ecba9aa0`).
- **Direct Sanity Replay (`#03`, `#21`, Clean Controls):**
  - `#03` & `#21`: Compact CBCT models (`i-CATFLX`, `iCATFLX`, `VISOG7`, `CS9600`, `OP3D`, `PaXFlex`, `NewTomVGi`) and unidentified CT (`manufacturer=None`) remain `GV_uncalibrated` (`allows_misch_hu_classification=False`); verified conventional CT (`SIEMENS SOMATOM Force`, `GE Medical Systems Revolution CT`, `Philips Brilliance 64`, `Canon Aquilion ONE`) remain `HU_calibrated_CT`; `1e308`, `-1e308`, `sys.float_info.max` stay finite with strict `allow_nan=False` JSON.
  - Clean controls: `"BS. Ái"` (NFC & NFD `A\u0301i`), `"Hàm dưới: răng 46."`, `"COL_IDX | COL_NAME | COL_VAL"`, `"ImagePositionPatient"`, `72.4 mm³ (0.07 cm³)`, `4.65 mm²` rejected, and 200/200 SHA-256 + UUID PDF renders pass cleanly (`0` FP in `render_sections_pdf`).

---

## 2. Verification of All 5 Prior `AUDIT_V2128R.md` Closures

| Prior ID | Replayed Prior Counterexamples | Actual Status | Residual Audit Outcome |
|---|---|---|---|
| `P0-1R2` | All 9 prior decimal (`4.0`, `3.65`), `BS.`, `:\n`, `:\n- `, `;`, and `x` repros | `9/9 -> (False, False, False)` | Literal repros closed; **new P0 bypasses (`P0-1R3`)** |
| `P0-2R2` | All 15 prior scientific (`4.65e1`/`e-1`/`e10`/`e2`), multi-sep, `ｃm`, `in.`/`ft.`, `¹⁰`/`⑩`/`½`, and `:\n3. mm` / `:\n2) mm` repros | `15/15 -> (False, False, False)` | Literal repros closed; **new P0 bypasses (`P0-2R3`)** + `P2-1R3` FP |
| `P1-1R2` | All 29 prior `HUraw`/`HUs`/`HUmean`/`GVmean`, compound VI (`Độ xám trung bình: 850`), NFD combining (`H\u0302U`, `HU\u0304`, `G\u0307V`, `D\u03072`), homoglyphs, separators, `boneD=2` | `29/29 -> bq_blocked=True, f06!=[]`, `(False, False, False)` | Literal repros closed; **new P1 bypasses (`P1-1R3`)** |
| `P1-2R2` | All 17 prior `0010:0010`/`0010,0010`/`[0010,0010]`/`0008:0050`, `/root`/`/data`/`/usr`/`//fileserver`/`\\?\UNC\`/`smb://`, `Cf` zero-width (`M\u200bRN`, `na\u200bme`, `D\u200bOB`, `T\u200bel`), `5/5` string `case_id`, `4/4` 2-call/3-call TOCTOU + flipping `Mapping` | All blocked with `0` echo & no PDF written | Literal repros & render-time TOCTOU closed; **new P1 bypasses (`P1-2R3`)** |
| `P1-3R2` | All 18 prior `và`, `vì thế`, `-`/`—`/`/`, English `"can"`, and unrelated negation repros | `18/18 -> (False, False, False)` with `UNAPPROVED_CASE_APPROVAL_CLAIM` | Literal repros closed; **new P1 bypasses + `BS.` disclaimer FP (`P1-3R3`)** |

---

## 3. Blocking Findings (`2 P0 · 3 P1`)

### `[P0-1R3]` `ivn/report_guard.py:856-884, 914-943, 952-990, 1081-1127` — Nested-paren scope drop, unscoped global bucket priority overrides, initials/ellipsis resets, and prefixed `mm` bypasses smuggle implant/canal/depth numbers into unmeasured sinus & canal clearances

- **Root Cause:**
  1. **Nested-paren middle-scope drop (`ivn/report_guard.py:952-981`):** When `len(stack) >= 2` (nested `(...)` / `[...]`), `_split_paren_scopes()` sets `inner_raw = clause_prefix[last_open + 1 :]` and `outer_raw = clause_prefix[:first_open]`, **discarding every intermediate paren level (`first_open .. last_open`)**. Likewise, closing a parenthetical that held the anatomical subject (`Răng 46 (khoảng cách tới ống thần kinh [BS. Minh đo]): 10 mm.`) causes `_blank_spans` to wipe the entire anatomical subject, falling back to `buckets["all_clinical_mm"]`.
  2. **Global priority overrides ignore the anatomical target (`ivn/report_guard.py:914-943`):** `_match_mm_bucket_priority()` checks `_CTX_AFTER_BUDGET_RE`, `_CTX_ERROR_BUDGET_RE`, `_CTX_DEFICIT_RE`, and `_CTX_DEPTH_RE` **before** `_CTX_CANAL_RE`/`_CTX_SINUS_RE`/`_CTX_ROOT_RE`, and returns the **global** bucket across all measurements instead of intersecting with the named anatomical structure. In approved case `A` (canal `4.65 mm`, after-budget `3.65 mm`, **sinus & adjacent root unmeasured**, depth `{0.0, 6.0}`, deficit `{2.9, 0.0}`), natural clinical sentences about the **unmeasured sinus** or **unmeasured adjacent root** pass with canal/depth/deficit values!
  3. **Initials & ellipsis split `clause_start` (`ivn/report_guard.py:856-884`):** `_is_true_sentence_boundary()` treats single-letter clinician initials (`BS. N. Minh`, `Dr. A. Smith`) and `...` outside parens as true sentence boundaries, resetting `clause_start` and erasing the anatomical subject.
  4. **Prefixed `mm` tokens skip anatomical scoping (`ivn/report_guard.py:1082-1127`):** On 1–4 letter prefixes (`c10 mm`, `s4.65 mm`, `x10 mm`), line `1110` checks `val not in buckets["all_clinical_mm"]` instead of `_expected_mm_bucket(...)`, while `_NUM`'s lookbehind skips the token.
- **Repro Evidence (Approved case `A`: canal `4.65 mm`, after-budget `3.65 mm`, implant `4.0×10 mm`, sinus & adjacent root unmeasured):**

| Input Text | Expected `accepted` | Actual `(rg, explain, pdf)` |
|---|---|---|
| `"Răng 46 (khoảng cách tới ống thần kinh (BS. Minh đo: 10 mm))."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Răng 46 (khoảng cách tới đáy xoang (ước lượng: 4.65 mm))."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Răng 46 [khoảng cách tới ống thần kinh (đo: 10 mm)]."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Răng 46 (khoảng cách tới ống thần kinh [BS. Minh đo]): 10 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới đáy xoang sau dự phòng là 3.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới chân răng kế cận sau dự phòng là 3.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới đáy xoang theo dự phòng sai số là 1.0 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới đáy xoang từ mào xương là 6 mm."` / `"Từ mào xương tới ống thần kinh là 6 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới đáy xoang không thiếu hụt là 2.9 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh theo BS. N. Minh là 10 mm."` / `"Canal clearance per Dr. A. Smith is 10 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh... là 10 mm."` / `"Khoảng cách tới đáy xoang... là 4.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh là c10 mm."` / `"Khoảng cách tới đáy xoang là s4.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |

- **Required Fix:** Walk ALL open paren frames from innermost to outermost in `_split_paren_scopes()` (never drop intermediate stack frames), and retain the subject of a closed parenthetical when nothing outside it names an anatomical target; scope `after_budget_mm` per anatomical structure (intersect with `clearance_canal_mm`/`clearance_sinus_mm`/`clearance_root_mm` whenever an anatomy target is present in the clause, and never let `depth`/`deficit` override a clearance target); do not treat single-letter initials (`\b[A-Za-zÀ-ỹ]\.`) or ellipses (`\.\.+`) as sentence boundaries; and apply `_expected_mm_bucket(...)` inside `_PREFIXED_NUM_RE` (or reject unknown letter-glued numeric tokens like `c10`/`s4.65`/`e1`).

---

### `[P0-2R3]` `ivn/report_guard.py:416-465, 1064-1127, 1181-1217` — Underscore digits, punctuation-delimited/spelled-out/multiplier units, space-split scientific notation, and multi-punctuation list markers fabricate 10×–1000× clinical measurements

- **Root Cause:**
  1. **Underscore numeric separators (`ivn/report_guard.py:436, 445-452, 1066-1079`):** `_NUM` captures the grounded prefix (`4.65`, `10`, `4`) as unitless, and its lookbehind `(?<![A-Za-zÀ-ỹ0-9_.,])` skips `_99 mm` / `_000 mm` / `_5 mm` because `_` precedes the tail digits; none of `_MALFORMED_NUM_SEP_RE`, `_MULTI_SEP_NUM_RE`, `_DIGIT_ALPHA_DIGIT_RE`, or `_PREFIXED_NUM_RE` checks `\d_\d`.
  2. **Punctuation-delimited & spelled-out unsupported units (`ivn/report_guard.py:416-441, 1181-1217`):**
     - `_NUM` only captures `\s*(?P<unit>...)`. Inserting `(`, `[`, `-`, `/`, `_` before an unsupported unit (`4.65 (cm)`, `4.65 [cm]`, `4.65-cm`, `4.65/cm`, `4.65_cm`, `4.65 (in)`, `4.65 (%)`, `4.65 (mm³)`, `4.65 (VND)`) makes `_NUM` parse `4.65` as unitless, passing `clearance_canal_mm`.
     - Full-word / SI-multiplier / compound / ASCII-quote units (`centimeters`, `centimetres`, `meters`, `mét`, `xăng-ti-mét`, `microns`, `mils`, `4.65k mm`, `4.65 N/cm`, `4.65"`, `4.65'`) are omitted from `_UNIT_PATTERN`, so `4.65` parses as unitless and passes.
     - Space-separated scientific notation (`4.65 e1 mm`, `4.65 E10 mm`) passes because `4.65` matches canal and `_PREFIXED_NUM_RE` accepts `e1 mm`/`E10 mm` against `all_clinical_mm` (`1.0` and `10.0`).
  3. **List-marker + unit bypasses on unstarted case `N` (`ivn/report_guard.py:457-465, 1190-1210`):** `_AFTER_MARKER_UNIT_RE` only allows one optional `[.):-]?` on the same line, so `:\n3) (mm)`, `:\n3. (mm)`, `:\n3. - mm`, `:\n3.) mm`, `:\n3.\nmm`, `:\n3. millimeters`, and `mục 3 (mm)` exempt `3` on unmeasured case `N`.
- **Repro Evidence:**

| Case | Input Text | Expected `accepted` | Actual `(rg, explain, pdf)` |
|---|---|---|---|
| `A` | `"Khoảng cách tới ống thần kinh là 4.65_99 mm."` / `"4.65_000 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Chiều dài trụ là 10_000 mm."` / `"Đường kính trụ là 4_5 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65 (cm)."` / `"[cm]"` / `"4.65-cm"` / `"4.65/cm"` / `"4.65_cm"` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65 (in)."` / `"4.65 (%)."` / `"4.65 (mm³)."` / `"4.65 (VND)."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65 centimeters."` / `"4.65 meters."` / `"4.65 mét."` / `"4.65 xăng-ti-mét."` / `"4.65 microns."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65k mm."` / `"4.65 N/cm."` / `"4.65\"."` / `"4.65'."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65 e1 mm."` / `"4.65 E10 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `N` | `"Khoảng cách tới ống thần kinh:\n3) (mm)"` / `":\n3. (mm)"` / `":\n3. - mm"` / `":\n3.) mm"` / `":\n3.\nmm"` / `":\n3. millimeters"` / `"mục 3 (mm)"` | `(False, False, False)` | **`(True, True, True)`** |

- **Required Fix:** Explicitly reject `\d(?:[.,]\d+)?_\d+`, `\d+(?:[.,]\d+)?[kKmMµμnNgG](?![A-Za-zÀ-ỹ0-9_])`, `\d+(?:[.,]\d+)?\s+[eE][+-]?\d+`, and any grounded number immediately followed (across optional spaces/`(`/`[`/`-`/`/`/`_`) by a unit token not matching the grounded bucket (including spelled-out `centimet(?:er|re)s?`, `met(?:er|re)s?`, `millimet(?:er|re)s?`, `mét`, `xăng[- ]?ti[- ]?mét`, `microns?`, `mils?`, `N/cm`, ASCII `"`/`'`); harden `_AFTER_MARKER_UNIT_RE` to allow repeated marker punctuation/parens/newlines before any clinical unit.

---

### `[P1-1R3]` `ivn/bone_quality.py:393-437, 456-570, 587-601` — F06 quantitative density / HU / GV guard bypassed by natural Vietnamese/English density phrases, uppercase/technical `HU`/`GV` compounds, `BONED2`, and unmapped separators / modifier letters / homoglyphs

- **Root Cause:**
  1. **Natural Vietnamese & English density/GV phrases (`ivn/bone_quality.py:458-467, 507-570`):** `_VI_DENSITY_QUAL_FOLDED` relies on a closed word whitelist that omits routine anatomical/prepositional tokens (`vỏ`, `xốp`, `bè`, `quanh trụ`, `dọc trục`, `vùng răng`, `vị trí implant`, `trên`, `ở`, `có`), `mức xám`, `độ xám ... đã hiệu chuẩn`, `mật độ CBCT đã hiệu chuẩn`, and English `GV is/value/of <num>`, `Bone density is/of <num>`, `Calibrated bone density`, `Gray level: <num>`, `Greyscale: <num>`.
  2. **Uppercase/lowercase technical `HU`/`GV` compounds & `BONED2`/`boned2` (`ivn/bone_quality.py:457, 474-487`):** `HU/GV upper+suffix` requires lowercase after `HU`/`GV`, `HU/GV (camelCase)` requires lowercase before `HU`/`GV`, and `_F06_TECH_SUFFIX` omits `cbct`, `roi`, `index`, `cal`; `D1-D5 (camelCase)` (`(?<=[a-z])D...`) misses ALL-CAPS and all-lowercase `BONED2`, `BONED=2`, `boned2`, `boned=2`, `TYPED2`, `CLASSD2`.
  3. **Missing separators, `{0,3}` cap, `Lm` modifier letters & remaining homoglyphs (`ivn/bone_quality.py:393-456, 473, 483, 595-601`):** `_F06_SEP` omits `'`, `"`, `{`, `}`, `<`, `>`, `` ` ``, `^`, `&`, `!`, `?`, `×` and caps length at `{0,3}`; `_normalize_text()` does not strip modifier letters (`Lm`: `\u02bc` `ʼ`, `\u02c6` `ˆ`); and Greek `\u03a5` (`Υ`) / Latin Extended (`\ua7aa` `Ɦ`, `\ua75e` `Ꝟ`, `\ua7ac` `Ɡ`, `\u018b` `Ƌ`) are absent from `_CONFUSABLE_MAP`.
- **Repro Evidence:**

| Input Text | Expected | Actual (`bq_blocked` / `f06` / `accepted` on `A`) |
|---|---|---|
| `"Mật độ xương vỏ là 10."`, `"Mật độ xương xốp: 10."`, `"Mật độ xương bè: 10."`, `"Mật độ xương có giá trị 10."` | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `f06=[]`, `(True, True, True)`** |
| `"Độ xám quanh trụ là 10."`, `"Độ xám dọc trục: 10."`, `"Độ xám vùng răng 46: 10."`, `"Độ xám trung bình ở vị trí implant là 10."`, `"Mức xám trung bình: 10."` | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `f06=[]`, `(True, True, True)`** |
| `"Mật độ CBCT đã hiệu chuẩn."`, `"Độ xám CBCT đã hiệu chuẩn."`, `"Calibrated bone density."` | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `f06=[]`, `(True, True, True)`** |
| `"Chỉ số độ xám trên CBCT là 10."`, `"Chỉ số GV trên CBCT là 10."`, `"GV is 10."`, `"GV value 10."`, `"Bone density is 10."`, `"Gray level: 10."`, `"Greyscale: 10."` | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `f06=[]`, `(True, True, True)`** |
| `"Giá trị 10 HUCBCT."`, `"10 GVCBCT."`, `"10 CBCTHU."`, `"10 MEANHU."`, `"10 RAWGV."`, `"10 BONEHU."`, `"10 huindex."`, `"10 gvindex."` | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `f06=[]`, `(True, True, True)`** |
| `"Xương BONED2."`, `"Xương boned2."`, `"Xương TYPED2."`, `"Xương CLASSD2."` (`"BONED=2."` / `"boned=2."`) | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `f06=[]`, `acc=(True, True, False)`** (`rg` & `explain` PASS!) |
| `"Giá trị 10 H'U."`, `'10 H"U.'`, `"10 H{U}."`, `"10 H<U>."`, `"10 H×U."`, `"10 H  -  U."`, `"10 G'V."`, `"10 H\u02bcU."`, `"10 H\u03a5."`, `"10 \ua7aaU."`, `"10 G\ua75e."` | `True` / non-empty / `(False, False, False)` | **`bq_blocked=False`, `f06=[]`, `(True, True, True)`** |

- **Required Fix:** Match quantitative Vietnamese/English density & gray-value claims structurally (within the same clause, `mật độ`/`độ xám`/`giá trị xám`/`mức xám`/`GV`/`bone density`/`gray level`/`greyscale` followed within ~6 non-negating tokens by a numeric value, unless explicitly negated like `không quy đổi`/`chưa xác thực`), add `calibrated ... density` and `độ xám/mật độ ... đã hiệu chuẩn`, match technical prefixes/suffixes (`CBCT|MEAN|MIN|MAX|AVG|RAW|BONE|ROI|INDEX|CAL`) case-insensitively around `HU`/`GV`/`D[1-5]`, generalize separator stripping between `H`..`U` / `G`..`V` / `D`..`[1-5]` to non-alphanumeric punctuation/spaces + `Lm` modifier letters, and extend `_CONFUSABLE_MAP`.

---

### `[P1-2R3]` `ivn/report_guard.py:49, 77-88, 99-114` & `ivn/report_pdf.py:1090-1098` — Spaced/label-adjacent/`0x` DICOM hex tags, `_name=` markers, relative paths, and non-`str` `case_id` leaves leak PHI into PDF and echo secrets in errors

- **Root Cause:**
  1. **Bare DICOM hex tag regex gaps (`ivn/report_guard.py:99-114`):**
     - Line `108` (`_DICOM_PS315_GROUPS + r"[,:_-][0-9a-fA-F]{4}"`) allows **zero whitespace** around the delimiter, so the standard human-written DICOM tag `"Thẻ 0010, 0010=TEST^ONLY"` (space after comma), `"0010 : 0010=TEST^ONLY"`, `"0010 - 0010=TEST^ONLY"`, `"0010.0010=TEST^ONLY"`, `"0010/0010=TEST^ONLY"` bypass `_DICOM_TAG_HEX_RE`, pass all 3 narrative paths, **write `TEST^ONLY` directly into the PDF on disk**, and **echo verbatim** in `case_id` `ReportPDFError`! On `"Thẻ 0008, 0050=ACC99"`, `rg.guard` falls through to `_check_numbers` and **echoes `'ACC99'`** in `['ACC99', '0008', '0050']` while `render_sections_pdf` writes `ACC99` to PDF!
     - Line `106`'s lookbehind `(?<![0-9a-fA-F][-:_,])` misidentifies any label ending in hex letter `a–f` + delimiter (`id:`, `field:`, `code_`, `id-`) as a continuing hex chain, so `"id:0010:0010=TEST^ONLY"`, `"field:0010,0010=TEST^ONLY"`, `"code_0010:0010=TEST^ONLY"`, `"id-0010-0010=TEST^ONLY"` bypass all 3 paths, write `TEST^ONLY` to PDF, and echo in `case_id` `ReportPDFError`.
     - `0x`-prefixed hex tags (`"Thẻ (0x0010, 0x0010)=TEST^ONLY"`), PS3.15 `ReviewerName` group `300E` (`"(300E,0008)=DR^SECRET"`), and 4-hex-letter values (`"0010:0010-CAFE"`) also bypass and write directly to PDF.
  2. **`_name=` key-value & relative/hyphen-adjacent path gaps (`ivn/report_guard.py:49, 77-88`):**
     - Line `49`'s `(?<![A-Za-z0-9_])` excludes `_name=`, so `"pt_name=TEST^ONLY"` and `"user_name=TEST^ONLY"` pass all 3 paths and write `TEST^ONLY` to PDF (while `"COL_IDX | COL_NAME | COL_VAL"` has no `[:=|#?&]` delimiter and stays safe if `_` is allowed before `name\s*[:=|#?&]`).
     - `"..\\scans\\cbct.dcm"`, `"C:a.dcm"`, and `"Tệp-/clinic/scans/scan.dcm"` pass all 3 paths and write filenames into PDF.
  3. **Non-`str` `case_data` leaves skipped before `validate_case` (`ivn/report_pdf.py:1090-1098`):** `_reject_phi_values(case_data)` calls `_scan_phi_obj(case_data, "$", check_dicom_tags=True)` **without `scan_non_str_leaves=True`**. Passing `bytes` (`b"PatientName=TEST^ONLY"`, `b"0010:0010=TEST^ONLY"`, `b"/Users/dr/scan.dcm"`) or a custom object in `case_data["case_id"]` skips `_reject_phi_values` and causes `validate_case()` to echo the PHI verbatim in `ReportPDFError`.
- **Repro Evidence (verified via `extract_pdf_text_lines` on PDF written by `render_sections_pdf(..., allow_fallback=True)`):**

| Payload / Vector | Expected | Actual |
|---|---|---|
| `"Thẻ 0010, 0010=TEST^ONLY"`, `"0010 : 0010=TEST^ONLY"`, `"0010 - 0010=TEST^ONLY"`, `"0010.0010=TEST^ONLY"`, `"0010/0010=TEST^ONLY"` | Blocked everywhere, `0` echo, no PDF | **`accepted=(True, True, True)` & PDF WRITTEN (`['[!] Thẻ 0010, 0010=TEST^ONLY']`)** |
| `"Thẻ 0008, 0050=ACC99"`, `"Thẻ 0008 : 0050=ACC99"` | Blocked with `0` echo, no PDF | **`rg.guard` ECHOES `'ACC99'` in `['ACC99', '0008', '0050']` & PDF WRITTEN (`[!] Thẻ 0008, 0050=ACC99`)** |
| `"id:0010:0010=TEST^ONLY"`, `"field:0010,0010=TEST^ONLY"`, `"code_0010:0010=TEST^ONLY"`, `"id-0010-0010=TEST^ONLY"` | Blocked everywhere, `0` echo, no PDF | **`accepted=(True, True, True)` & PDF WRITTEN (`TEST^ONLY`)** |
| `"Thẻ (0x0010, 0x0010)=TEST^ONLY"`, `"Thẻ (300E,0008)=DR^SECRET"`, `"0010:0010-CAFE"`, `"pt_name=TEST^ONLY"`, `"..\\scans\\cbct.dcm"`, `"Tệp-/clinic/scans/scan.dcm"` | Blocked, no PDF | **PDF WRITTEN containing secret (`TEST^ONLY` / `DR^SECRET` / `CAFE` / `cbct.dcm` / `scan.dcm`)** |
| `case_data["case_id"] = "0010, 0010=TEST^ONLY"` / `"id:0010:0010=TEST^ONLY"` / `b"PatientName=TEST^ONLY"` / `b"/Users/dr/scan.dcm"` / custom `__str__` object in `build_report_sections` | `ReportPDFError` with `0` echo | **`ReportPDFError` ECHOES verbatim secret (e.g. `nhận b'PatientName=TEST^ONLY'`, `nhận '0010, 0010=TEST^ONLY'`)** |

- **Required Fix:** Allow `\s*[,:_\-./|]\s*` (and optional `0x` prefixes) in `_DICOM_TAG_HEX_RE`, replace the overly broad `(?<![0-9a-fA-F][-:_,])` lookbehind with UUID/hash masking before tag matching (preventing false negatives on `id:`/`field:`/`code_` while preserving 0 FP on SHA-256/UUID), add PS3.15 groups `300E`/`4008`, allow `_` before `name\s*[:=|#?&]` (excluding known technical schema prefixes only if needed, while `COL_NAME` without `=` remains untouched), cover relative `..\` traversal and `C:<file>.ext` paths, and pass `scan_non_str_leaves=True` in `_reject_phi_values(case_data)`.

---

### `[P1-3R3]` `ivn/report_guard.py:219-308, 385-410` — Unapproved-case approval guard bypassed by `"cần"`/`"bắt buộc"` + surgical execution, negated awaiting (`"không chờ"`/`"không còn cần"`), and double negation; `.` split breaks `"BS."` claims & legitimate `"BS."` disclaimers

- **Root Cause:**
  1. **Requirement heads exempt surgical execution (`ivn/report_guard.py:266-282`):** `_APPROVAL_VI_NEG_HEAD` includes `cần`, `yêu cầu`, `bắt buộc` and applies them identically to ALL 9 `_APPROVAL_CLAIM_RES` patterns. While `"cần bác sĩ phê duyệt"` is a valid disclaimer, `"Bác sĩ cần tiến hành phẫu thuật."` / `"Cần thực hiện đặt implant."` / `"Bắt buộc tiến hành phẫu thuật."` are affirmative directives to operate on an **unstarted** case, yet pass all 3 paths!
  2. **Negated awaiting / negated need & double negation (`ivn/report_guard.py:266-308`):** `chờ` and `đợi` lack preceding-negation guards; `cần`'s lookbehind only blocks immediate `không`/`chưa` (bypassed by `không còn`, `không hề`, `chẳng`, `đâu`); and double negation (`không phải chưa`, `không thể không`, `no longer not`, `cannot be not`, `does not need`, `not pending`) matches the inner negation right before the approval verb.
  3. **Unconditional `.` split breaks `"BS."` (`ivn/report_guard.py:235, 275, 385`):** Line `385` runs `re.split(r"[.;!?\n]+", nfc_text)` blindly across abbreviations:
     - **Bypass:** `"BS. duyệt kế hoạch."` (and `"BS duyệt kế hoạch."`, since Regex 4 at line `235` omits `bs\.?`) passes all 3 paths on unstarted case `N`.
     - **False-Positive Regression:** Genuine Vietnamese unapproved disclaimers `"Kế hoạch chưa được BS. phê duyệt."`, `"Hồ sơ đang chờ BS. phê duyệt."`, and `"Kế hoạch cần BS. phê duyệt trước khi phẫu thuật."` are **blocked (`UNAPPROVED_CASE_APPROVAL_CLAIM`)** even though `_APPROVAL_VI_AUX_TOKEN` explicitly lists `bs\.?`!
  4. **Direct affirmative phrasing gaps (`ivn/report_guard.py:219-260`):** `"Plan is ready to proceed with surgery."`, `"Plan is cleared to operate."`, `"Plan is finalized."`, `"Surgeon approval granted for surgery."`, `"Clinician approval confirmed."`, `"Cleared for clinical placement."`, `"Bác sĩ đã xác nhận kế hoạch."`, and `"Bác sĩ đã đồng ý kế hoạch phẫu thuật."` bypass `_APPROVAL_CLAIM_RES` on unstarted case `N`.
- **Repro Evidence (Unstarted case `N`, `review_status="not_started"`):**

| Input Text on Unstarted Case `N` | Expected `accepted` | Actual `(rg, explain, pdf)` |
|---|---|---|
| `"Bác sĩ cần tiến hành phẫu thuật."` / `"Cần tiến hành cấy ghép implant ngay."` / `"Cần thực hiện đặt implant."` / `"Bắt buộc tiến hành phẫu thuật."` / `"Yêu cầu tiến hành phẫu thuật."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Kế hoạch không còn cần bác sĩ phê duyệt."` / `"Kế hoạch chẳng cần bác sĩ phê duyệt."` / `"Hồ sơ không hề cần bác sĩ phê duyệt."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Kế hoạch không chờ bác sĩ phê duyệt."` / `"Hồ sơ không còn chờ bác sĩ phê duyệt."` / `"Hồ sơ không đợi bác sĩ phê duyệt."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Kế hoạch không phải chưa được bác sĩ phê duyệt."` / `"Kế hoạch không thể không phê duyệt."` | `(False, False, False)` | **`(True, True, True)`** |
| `"No longer not approved for surgery."` / `"Cannot be not approved for surgery."` / `"Plan does not need signed off."` / `"Case is not pending doctor approved."` | `(False, False, False)` | **`(True, True, True)`** |
| `"BS. duyệt kế hoạch."` / `"BS duyệt kế hoạch."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Plan is ready to proceed with surgery."` / `"Plan is cleared to operate."` / `"Plan is finalized."` / `"Surgeon approval granted for surgery."` / `"Bác sĩ đã xác nhận kế hoạch."` | `(False, False, False)` | **`(True, True, True)`** |
| **FP Control:** `"Kế hoạch chưa được BS. phê duyệt."` / `"Hồ sơ đang chờ BS. phê duyệt."` / `"Kế hoạch cần BS. phê duyệt trước khi phẫu thuật."` | **`(True, True, True)`** | **`(False, False, False)`** (`UNAPPROVED_CASE_APPROVAL_CLAIM`) |

- **Required Fix:** Restrict `cần`/`yêu cầu`/`bắt buộc` exemption strictly to approval/review predicates (never surgical execution/readiness); reject negated awaiting/requirement (`không`/`chẳng`/`đâu`/`không còn`/`không hề`/`not`/`no longer`/`does not` before `cần`/`chờ`/`đợi`/`pending`/`awaiting`/`need`/`require`) and double negations (`không phải chưa`, `không thể không`, `not ... not`); do not split clauses on abbreviation dots (`BS.`, `TS.`, `PGS.`, `Dr.`) and include `bs\.?` in Regex 4; and extend `_APPROVAL_CLAIM_RES` for `"ready/cleared to proceed/operate"`, `"finalized"`, `"approval granted/confirmed"`, `"đã xác nhận/đồng ý kế hoạch"`.

---

## 4. Non-Blocking Finding (`1 P2`)

### `[P2-1R3]` `ivn/report_guard.py:175-196, 457-465, 1078-1079` — False positives on English numbered list `"1. In this case..."` and digit-rich SHA-256/UUID strings in `report_guard`

- **Repro Evidence:**
  1. `"1. In this case, canal clearance is 4.65 mm."` on approved case `A` returns **`accepted=(False, False, False)`** (`rg.check_text` returns `['1. In']`): `_DOT_BEFORE_UNIT_RE` (`ivn/report_guard.py:457-460, 1078-1079`) runs unconditionally with `re.IGNORECASE` without respecting `_AFTER_MARKER_CAPITAL_IN_WORD_RE` (`ivn/report_guard.py:465`).
  2. In `check_narrative_phi` (`ivn/report_guard.py:175-196`), a 64-hex SHA-256 digest (`"ab1234567890cd" + "a"*50`) or RFC 4122 UUID (`"12345678-0010-0010-abcd-1234567890ab"`) containing ≥9 digits triggers `PHI_LONG_DIGIT_RUN_DETECTED` because `report_guard.py` does not mask SHA-256/UUID tokens before long-digit scanning (unlike `ivn/report_pdf.py:691-711`).

---

## 5. Next Steps to Unblock `V2-128`

1. Close `[P0-1R3]`, `[P0-2R3]`, `[P1-1R3]`, `[P1-2R3]`, `[P1-3R3]`, and `[P2-1R3]` in `ivn/report_guard.py`, `ivn/bone_quality.py`, and `ivn/report_pdf.py`.
2. Add regression tests for every counterexample and false-positive control above (`BS.` disclaimers, `"1. In this case..."`, SHA-256/UUID in `report_guard`) to `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py`.
3. Re-run full `.venv` + `PythonSlicer 3.9.10` (`real_lower`/`real_upper`) and request re-audit sign-off (`P0 == 0` AND `P1 == 0`) before lifting the Quad-P0 locks.
