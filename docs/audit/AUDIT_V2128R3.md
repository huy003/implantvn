VERDICT: FAIL

# Independent Opposite-Model Adversarial Core P0 Re-Audit — `AUDIT-V2128R3` (`V2-128 R4`)

- **Audited Commit SHA:** `92174be7` (`team/AUDIT-V2128`, `V2-128 R4`)
- **Main Base SHA:** `9bbd2f86`
- **Finding Counts:** `P0: 2 | P1: 3 | P2: 1 | P3: 0`
- **Decision:** **HOLD / DO NOT LIFT P0 LOCKS.** Every literal counterexample and control from `docs/audit/AUDIT_V2128R2.md` (`16/16` `P0-1R3`, `31/31` `P0-2R3`, `44/44` `P1-1R3`, `19/19` + `6/6` `case_id` `P1-2R3`, `27/27` + `4/4` `BS.` controls `P1-3R3`, `P2-1R3`), plus `#03` CBCT/CT calibration, `#21` overflow-safe ring means, and TOCTOU flipping `Mapping`/cell checks are closed, **but 5 blocking residual structural bypass classes (`2 P0 · 3 P1`) and 1 false-positive regression (`1 P2`) remain** across `ivn/report_guard.py`, `ivn/bone_quality.py`, and `ivn/report_pdf.py`.

---

## 1. Static Gates, Pytest & Sandbox Runtime Scope

- **Runtime:** Python `3.14.6` (`ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py`).
- **Python 3.9 AST Compatibility (`ast.parse(..., feature_version=(3, 9))`):** `AST_39_OK` on all 4 audited Python files (`ivn/bone_quality.py`, `ivn/report_guard.py`, `ivn/report_pdf.py`, `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py`).
- **Portability (`python3 scripts/check_portability.py ivn slicer scripts`):** `OK: 0 portability violations found.`
- **Windows Readiness (`python3 scripts/check_windows_readiness.py ivn slicer scripts`):** `Windows readiness: 270 files, 0 findings (advisory)`.
- **Pytest inside sandbox (`PYTHONPATH=".:slicer/ImplantVN" python3 -m pytest -q tests/test_bone_quality.py tests/test_core.py`):** **`129 passed, 0 failed`** (`0.29s`; Lead already verified all 9 suites `701 passed, 0 failed` on `.venv 3.14.6` + headless `PythonSlicer 3.9.10` `real_lower`/`real_upper` at `92174be7`).
- **Direct Sanity Replay (`#03`, `#21`, Clean Controls):**
  - `#03` & `#21`: All 35+ CBCT vendors/compact models (`i-CATFLX`, `VISOG7`, `CS9600`, `VGi evo`, `SIEMENS GALILEOS`, `GE Dental CBCT`, `Orange Dental`, etc.) remain `GV_uncalibrated` (`allows_misch_hu_classification=False`); verified conventional CT (`SIEMENS SOMATOM Force`, `GE Medical Systems`) remain `HU_calibrated_CT`; `±1e308` and `±DBL_MAX` (uniform and sign-alternating fractional voxel coords) stay finite with strict `allow_nan=False` JSON.
  - Clean controls: `"1. In this case, canal clearance is 4.65 mm."`, `"BS. Ái"` (NFC & NFD), `"Hàm dưới: răng 46."`, `"COL_IDX | COL_NAME | COL_VAL"`, `"ImagePositionPatient"`, `4/4` `BS.` unapproved disclaimers, `build_report_sections` + `render_sections_pdf` on cases `A` and `N`, and `10,000` SHA-256/UUID tokens in `report_guard` (`0` FP) + `10,000` in `report_pdf` (`0` FP) all pass cleanly.

---

## 2. Verification of All 6 Prior `AUDIT_V2128R2.md` Closures

| Prior ID | Replayed Prior Counterexamples & Controls | Actual Status | Residual Audit Outcome |
|---|---|---|---|
| `P0-1R3` | All `16/16` nested-paren, unscoped `after_budget`/`error_budget`/`depth`/`deficit`, initials/ellipsis, and prefixed `mm` repros | `16/16 -> (False, False, False)` | Literal repros closed; **new P0 bypasses (`P0-1R4`)** |
| `P0-2R3` & `P2-1R3` | All `24/24` Case `A` + `7/7` Case `N` underscore/punct/spelled/SI/space-sci/list-marker repros + `"1. In this case..."` | `31/31 -> (False, False, False)`; `"1. In..." -> (True, True, True)` | Literal repros & `"1. In..."` FP closed; **new P0 bypasses (`P0-2R4`)** |
| `P1-1R3` | All `44/44` natural VI/EN density, calibrated, `HUCBCT`/`MEANHU`/`BONED2`, `Lm`, homoglyph repros + `"BS. Ái"` / `"Hàm dưới: răng 46"` | `44/44 -> bq=True, f06!=[]`, `(False, False, False)`; controls pass | Literal repros closed; **new P1 bypasses (`P1-1R4`)** |
| `P1-2R3` & `P2-1R3` | All `19/19` spaced/`0x`/`300E`/`pt_name=`/path + `6/6` `case_id` + TOCTOU `FlipSec`/`FlipCell`/`EvilStrRepr` + `COL_IDX` / `ImagePositionPatient` / `20,000` SHA-256+UUID | All blocked with `0` echo & no PDF written; controls `0` FP | Literal repros & TOCTOU closed; **new P1 leaks (`P1-2R4`) + `P2-1R4` FP** |
| `P1-3R3` | All `27/27` `"cần"`/`"bắt buộc"` execution, `"không chờ"`/double-neg, `"BS. duyệt"` repros + `4/4` `"BS. phê duyệt"` controls | `27/27 -> (False, False, False)`; `4/4` controls `(True, True, True)` | Literal repros & bare `BS.` FP closed; **new P1 bypasses + named-`BS.` FP (`P1-3R4`)** |

---

## 3. Blocking Findings (`2 P0 · 3 P1`)

### `[P0-1R4]` `ivn/report_guard.py:1164-1171, 1218-1255, 1324-1384` — Fixed-priority multi-subject resolution and newline-truncated `depth`/`deficit` scoping smuggle canal/depth/deficit/after-budget values into unmeasured sinus/root and wrong clinical fields

- **Root Cause:**
  1. **Fixed subject priority ignores rightmost target & multi-target conjunctions (`ivn/report_guard.py:1164-1171, 1218-1255`):**
     - `_find_clearance_anatomy(span)` tests `_CTX_CANAL_RE` → `_CTX_SINUS_RE` → `_CTX_ROOT_RE` in hardcoded order rather than resolving the **rightmost** (closest) anatomical subject before the number (or intersecting buckets when multiple targets are conjoined, e.g. `"ống thần kinh và đáy xoang đều là 4.65 mm"`).
     - `_match_mm_bucket_or_modifier(span, buckets)` unconditionally prioritizes `canal`/`sinus`/`root` over `implant_diameter`, `implant_length`, and `ridge_width` regardless of position in the span.
     - Consequently, natural Vietnamese/English compound clauses mentioning the canal earlier smuggle `4.65 mm` into **unmeasured** sinus, **unmeasured** adjacent root, implant diameter (`4.0 mm`), implant length (`10.0 mm`), and ridge width (`4.1 / 7.0 mm`). Symmetrically, on a case with measured sinus (`8.2 mm`) and unmeasured root, `"Không va chạm đáy xoang và khoảng cách tới chân răng kế cận là 8.2 mm."` passes because `sinus` unconditionally beats `root`.
  2. **Newline splits `depth`/`deficit` from upstream clearance anatomy (`ivn/report_guard.py:1324-1384`):** When `imm_mod` is `"depth"` or `"deficit"`, line `1368` sets `cross_semi = False` and line `1331` slices `re.split(r"[\n;]+", scope)[:1]`, treating a colon-newline continuation (`:\n`) identically to `;`. Putting `:\n` after `"Khoảng cách tới đáy xoang"` or `"Khoảng cách tới ống thần kinh"` erases the clearance anatomy and falls back to global `depth_mm` (`6 mm`) or `deficit_mm` (`2.9 mm`).
  3. **Intervening non-clearance noun drops anatomy for `after_budget`/`error_budget` (`ivn/report_guard.py:1174-1194, 1340-1345`):** Returning `None` upon hitting `trụ implant`/`bề rộng sống hàm`/`thành xương` makes `_resolve_modifier_bucket("after_budget"|"error_budget", None, buckets)` fall back to the **global unscoped** `after_budget_mm` (`3.65 mm`) / `error_budget_mm` (`1.0 mm`) even inside a sinus clause.
  4. **Missing abbreviation (`ivn/report_guard.py:1074-1082`):** `_ABBREV_BEFORE_DOT_RE` omits `Assoc.`, so `"Assoc. Prof. Smith"` resets `clause_start`.
- **Repro Evidence (Approved case `A`: canal `4.65 mm`, after-budget `3.65 mm`, error-budget `1.0 mm`, implant `4.0×10 mm`, ridge width `4.1 / 7.0 mm`, depth `{0, 6}`, deficit `{2.9, 0}`, sinus & adjacent root unmeasured):**

| Input Text | Expected `accepted` | Actual `(rg, explain, pdf)` |
|---|---|---|
| `"Không va chạm ống thần kinh và khoảng cách tới đáy xoang là 4.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh đạt chuẩn nhưng tới đáy xoang là 4.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh và đáy xoang đều là 4.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"An toàn với ống thần kinh và khoảng cách tới chân răng kế cận là 4.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Canal is safe and sinus clearance is 4.65 mm."` / `"Canal is safe and root clearance is 4.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Trụ đặt gần ống thần kinh có đường kính 4.65 mm."` / `"... có chiều dài 4.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Bề rộng sống hàm gần ống thần kinh là 4.65 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới đáy xoang:\nđộ sâu là 6 mm."` / `":\nmào xương là 6 mm."` / `":\nkhông thiếu hụt là 2.9 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh:\nđộ sâu là 6 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới đáy xoang, trụ implant, sau dự phòng là 3.65 mm."` / `"... thành xương, theo dự phòng sai số là 1.0 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Khoảng cách tới ống thần kinh theo Assoc. Prof. Smith là 10 mm."` | `(False, False, False)` | **`(True, True, True)`** |
| *(Dual-anatomy case `A` + measured sinus `8.2 mm`, unmeasured root)* `"Không va chạm đáy xoang và khoảng cách tới chân răng kế cận là 8.2 mm."` | `rg=False` | **`rg=True`** |

- **Required Fix:** Resolve clinical subject cues in `_match_mm_bucket_or_modifier` / `_find_clearance_anatomy` by **rightmost match position** in `span` (and intersect buckets when multiple clearance targets are conjoined in the same segment without an intervening verb/conjunction reset like `"và ... đều"` or split on coordinating/contrastive conjunctions `và`/`nhưng`/`còn`/`and`/`but`/`while` before selecting the target); distinguish `;` (new sub-clause) from `:\n` (heading continuation) so `depth`/`deficit` under `"<anatomy>:\n..."` remain bound to the heading anatomy; never fall back to global `after_budget_mm`/`error_budget_mm` when an upstream clearance target exists in the same clause; and add `Assoc` to `_ABBREV_BEFORE_DOT_RE`.

---

### `[P0-2R4]` `ivn/report_guard.py:592-615, 637-662, 1437-1465, 1529-1622` — Wrapped/operator-delimited numbers, uncovered clinical/time/torque/currency units, `Lm` unit splitting, and `In <unit>` / operator list-marker evasion fabricate 10×–25,000× measurements and `null -> 3 mm` clearances

- **Root Cause:**
  1. **Wrapped & operator-separated numbers evade unsupported-unit checks (`ivn/report_guard.py:658-662, 1529-1556`):** `_PUNCT_DELIM_UNIT_RE` only allows `[-/_(\[\{:]` between the number and unit, omitting closing wrappers `)`, `]`, `}`, `"`, `'`, `”`, `’`, `>` and inline delimiters `=`, `*`, `~`, `+`, `·`, `•`, `,`, `;`, while `_TRAILING_QUOTE_UNIT_RE` skips paired quotes (`"4.65" cm`) without scanning what follows the closing quote. Thus `"(4.65) cm"`, `'"4.65" cm'`, `"(4.65) inches"`, `"(4.65) %"`, `"4.65 = cm"`, `"4.65 <cm>"`, etc. parse `4.65` as unitless and pass.
  2. **Uncovered clinical/time/torque/currency/unaccented-VN/SI units (`ivn/report_guard.py:592-615, 637-640`):** `_UNIT_PATTERN` omits `N-cm` / `N/mm` (line `606` allows only `[·./*]`), English time units (`months?`, `weeks?`, `days?`, `years?`, `hours?`, `minutes?`, `seconds?`), unaccented Vietnamese (`met`, `xang-ti-met`, `phan tram`), `rad`/`radians`, currency symbols/codes (`$`, `€`, `£`, `GBP`, `JPY`, including prefix `$25.000.000`), and SI prefixes `T`/`da`/`d`/`c` + standalone `4.65 k`.
  3. **List-marker + unit bypasses on unstarted case `N` (`ivn/report_guard.py:647-657, 1462-1465, 1603-1622`):**
     - The `"1. In this case..."` exemption checks `re.match(r"^[ \t]+[A-Za-z]+", ...)` (line `1463`) and `_AFTER_MARKER_CAPITAL_IN_WORD_RE` (line `655`) without checking that the word after `In` is NOT a clinical unit — so `":\n3. In mm"`, `":\n3. In cm"`, `":\n3. In centimeters"`, and `"mục 3. In mm"` bypass both checks and exempt `3` on unstarted case `N` (`null -> 3 mm`).
     - `_AFTER_MARKER_UNIT_RE` (`line 652`) omits `=`, `~`, `≈`, `*`, `<`, `>`, `"`, `'`, `|`, `→`, so `":\n3) = mm"`, `":\n3. ~ mm"`, `":\n3) <mm>"`, `':\n3) "mm"'`, `":\n3. ≈ mm"`, `"mục 3 = mm"` exempt `3` on unstarted case `N`.
  4. **`Lm` modifier letters split units (`ivn/report_guard.py:1438`):** `_check_numbers` does not strip Unicode category `Lm` (`\u02bc`), so `"4.65 c\u02bcm."` and `"4.65\u02bc cm."` parse `4.65` as unitless and pass.
- **Repro Evidence:**

| Case | Input Text | Expected `accepted` | Actual `(rg, explain, pdf)` |
|---|---|---|---|
| `A` | `"Khoảng cách tới ống thần kinh là (4.65) cm."` / `"[4.65] cm."` / `'"4.65" cm.'` / `"{4.65} cm."` / `"<4.65> cm."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là (4.65) %."` / `"(4.65) inches."` / `"(4.65) VND."` / `"(4.65) mm³."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65 = cm."` / `"4.65 * cm."` / `"4.65 <cm>."` / `"4.65 ~ cm."` / `"4.65 · cm."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Lực vặn trụ là 10 N-cm."` / `"Khoảng cách tới ống thần kinh là 4.65 N/mm."` / `"4.65 rad."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Thời gian hồi phục là 4 months."` / `"Healing takes 4 weeks."` / `"Follow-up in 10 days."` / `"Implant lasts 10 years."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Chi phí dự kiến là 25.000.000 $."` / `"Chi phí dự kiến là $25.000.000."` / `"4.65 €."` / `"4.65 £."` / `"4.65 GBP."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65 met."` / `"4.65 xang-ti-met."` / `"4.65 phan tram."` / `"4.65 T mm."` / `"4.65 c mm."` / `"4.65 k."` | `(False, False, False)` | **`(True, True, True)`** |
| `A` | `"Khoảng cách tới ống thần kinh là 4.65 c\u02bcm."` / `"4.65\u02bc cm."` | `(False, False, False)` | **`(True, True, True)`** |
| `N` | `"Khoảng cách tới ống thần kinh:\n3. In mm"` / `":\n3. In cm"` / `":\n3. In centimeters"` / `"mục 3. In mm"` | `(False, False, False)` | **`(True, True, True)`** |
| `N` | `"Khoảng cách tới ống thần kinh:\n3) = mm"` / `":\n3. ~ mm"` / `":\n3) <mm>"` / `':\n3) "mm"'` / `":\n3. ≈ mm"` / `"mục 3 = mm"` | `(False, False, False)` | **`(True, True, True)`** |

- **Required Fix:** Extend `_PUNCT_DELIM_UNIT_RE` and `_AFTER_MARKER_UNIT_RE` to cover closing wrappers (`)]}"'”’>`) and inline symbols (`=~≈*+·•,;<>|→`) before any unit token; reject prefix currency symbols (`$`, `€`, `£`, `¥`, `₫`) adjacent to numbers; add `N-cm`/`N/mm`, English time units, `rad`/`radians`, unaccented VI units (`met`, `xang-ti-met`, `phan tram`), currency symbols/ISO codes, and remaining SI prefixes (`T`/`da`/`d`/`c`, standalone `k`/`M`) to `_UNIT_PATTERN`/`_SI_MULTIPLIER_NUM_RE`; ensure the `"1. In <word>"` prose exemption checks that `<word>` is NOT itself a clinical unit (and that `In <unit>` never exempts list markers); and strip/forbid Unicode `Lm` modifier letters uniformly across `report_guard.py`.

---

### `[P1-1R4]` `ivn/bone_quality.py:560-608, 656-691` — Clause-wide calibration negation spoof, reversed Vietnamese calibration phrasing, blanket `clause_negated + ","` bypass, and reversed/synonym F06 density claims

- **Root Cause:**
  1. **Clause-wide negation cancels affirmative calibration claims (`ivn/bone_quality.py:661-668`):** `_F06_CLAUSE_SPLIT_RE` splits only on `.`/`!`/`?`/`;`/`\n` (not `,` or `nhưng`/`but`), and lines `661`/`665` suppress any calibrated claim whenever `chưa hiệu chuẩn` / `not calibrated` appears *anywhere* in the same clause.
  2. **Reversed Vietnamese calibration order omitted (`ivn/bone_quality.py:560-564`):** `_F06_VI_CALIBRATED_CLAIM_RE` requires `<density_term> ... đã hiệu chuẩn`, missing `"Đã hiệu chuẩn mật độ xương."`, `"Đã hiệu chuẩn độ xám CBCT."`, `"CBCT đã hiệu chuẩn mật độ."`.
  3. **Blanket `if clause_negated and "," in between: continue` bypass (`ivn/bone_quality.py:673, 686-687`):** Any unrelated negation matching `_F06_QUANT_CLAUSE_NEG_RE` (`chưa có`, `không dùng`, `not used`, `chưa hiệu chuẩn`, `chưa xác thực`) anywhere in the clause combined with any comma between the density head and the number disables quantitative-number detection completely (even though non-density numbers like `răng 46` and `6 mm` are already skipped by lines `682-685`).
  4. **Value-before-head & radiology density synonyms omitted (`ivn/bone_quality.py:580-608`):** `_F06_REVERSED_QUANT_RE` requires `là|is|equals|=`, missing `"10 đơn vị độ xám."`, `"10 đơn vị mật độ xương."`, `"Giá trị 10 cho mật độ xương."`, `"10 gray level."`, `"10 greyscale."`, `"10 bone density."`; and `_F06_QUANT_HEAD_FOLDED_RE` / `_F06_EN_CALIBRATED_CLAIM_RE` omit `"radiodensity"` (excluded by `(?<![a-z0-9])density`), `"CT number"` / `"CT value"`, `"tỷ trọng xương"` / `"tỉ trọng xương"`, `"độ cản quang xương"`, and `"bone attenuation"`.
- **Repro Evidence:**

| Input Text | Expected | Actual (`bq_blocked` / `f06` / `accepted` on `A`) |
|---|---|---|
| `"Hồ sơ chưa hiệu chuẩn, mật độ CBCT đã hiệu chuẩn."` / `"Thiết bị khác chưa hiệu chuẩn, nhưng mật độ xương CBCT đã hiệu chuẩn."` | `True` / non-empty / `(False, False, False)` | **`bq=False`, `f06=[]`, `(True, True, True)`** |
| `"Old scan not calibrated, calibrated bone density."` / `"Previous CBCT not calibrated, bone density is calibrated."` | `True` / non-empty / `(False, False, False)` | **`bq=False`, `f06=[]`, `(True, True, True)`** |
| `"Đã hiệu chuẩn mật độ xương."` / `"Đã hiệu chuẩn mật độ CBCT."` / `"Đã hiệu chuẩn độ xám CBCT."` / `"CBCT đã hiệu chuẩn mật độ."` | `True` / non-empty / `(False, False, False)` | **`bq=False`, `f06=[]`, `(True, True, True)`** |
| `"Mật độ xương, chưa có khuyết hổng, là 10."` / `"Độ xám, không dùng ghép xương, là 10."` / `"Bone density, not used for grafting, is 10."` | `True` / non-empty / `(False, False, False)` | **`bq=False`, `f06=[]`, `(True, True, True)`** |
| `"GV chưa hiệu chuẩn, giá trị là 10."` / `"Độ xám CBCT chưa hiệu chuẩn, giá trị là 10."` / `"Mật độ xương chưa xác thực, đo được là 10."` | `True` / non-empty / `(False, False, False)` | **`bq=False`, `f06=[]`, `(True, True, True)`** |
| `"10 đơn vị độ xám."` / `"10 đơn vị mật độ xương."` / `"Giá trị 10 cho mật độ xương."` / `"10 gray level."` / `"10 greyscale."` / `"10 bone density."` | `True` / non-empty / `(False, False, False)` | **`bq=False`, `f06=[]`, `(True, True, True)`** |
| `"Radiodensity is 10."` / `"Calibrated radiodensity."` / `"CT number is 10."` / `"CT value is 10."` / `"Tỷ trọng xương là 10."` / `"Độ cản quang xương là 10."` / `"Bone attenuation is 10."` | `True` / non-empty / `(False, False, False)` | **`bq=False`, `f06=[]`, `(True, True, True)`** |

- **Required Fix:** Scope calibration negation locally to the matched sub-clause (splitting on `,` and contrastive conjunctions `nhưng`/`but`/`however`, and checking negation immediately preceding the matched `hiệu chuẩn`/`calibrated` token); add reversed Vietnamese `"đã hiệu chuẩn ... mật độ/độ xám/gv"`; remove the blanket `if clause_negated and "," in between: continue` bypass (rely on explicit non-density unit/FDI skips and only allow non-density clauses without a bare quantitative density number); expand `_F06_REVERSED_QUANT_RE` for `<num> [đơn vị|units|cho|of]? <density_head>` and add `radiodensity`, `ct number`/`ct value`, `tỷ/tỉ trọng xương`, `độ cản quang`, and `bone attenuation`.

---

### `[P1-2R4]` `ivn/report_guard.py:79-92, 123-138, 160-191` & `ivn/report_pdf.py:755-758, 1279-1288, 1336-1337, 3665-3668` — `Lm` modifier letters, `;`/`\`/hex-adjacent DICOM tags, single-backslash Windows paths, and un-scrubbed error paths leak PHI into PDF and echo secrets

- **Root Cause:**
  1. **`Lm` modifier letters (`\u02bc` `ʼ`) evade PHI & DICOM scanners (`ivn/report_guard.py:162-175`, `ivn/report_pdf.py:755-758`, `ivn/phi_f06_guard.py:100, 335-342`):** Unlike `ivn/bone_quality.py:639`, neither `check_narrative_phi` nor `_normalize_for_phi` forbids or strips Unicode category `Lm`. Short PHI markers (`naʼme=`, `pt_naʼme=`, `MʼRN=`, `DʼOB=`, `Tʼel:`) and split DICOM hex tags (`00ʼ10:0010`) bypass PHI detection, write directly into PDF on disk, and cause `rg.guard` to fall through to `_check_numbers` and **echo `'88991'`/`'1990'`/`'12345'`**!
  2. **Remaining DICOM hex tag delimiters & hex-adjacent boundaries (`ivn/report_guard.py:123-138`):** `_DICOM_HEX_BRACKET_SEP` and `_DICOM_HEX_BARE_SEP` omit `;` and `\`, and `(?<![0-9a-fA-F])` / `(?![0-9a-fA-F])` miss hex-adjacent labels/suffixes (`id0010:0010`, `code0010:0010`, `0010,0010a`), writing `TEST^ONLY` directly to PDF.
  3. **Single-leading-backslash Windows root-relative paths (`ivn/report_guard.py:85, 88`):** `_NARRATIVE_PATH_RE` checks `dir\file.ext` and `\\server\share`, omitting Windows root-relative `\Users\dr\scan.dcm` and `\scans\cbct.dcm`, which pass all 3 paths and write directly to PDF.
  4. **Zero-echo scrubbing omitted on `drill_protocol_status_code` & `generate_report_pdf_from_file` (`ivn/report_pdf.py:1284-1288, 1336-1337, 3665-3668`):**
     - `build_report_sections(A, drill_protocol_status_code=b"PatientName=TEST^ONLY")` (or a custom object) skips `_scan_phi_obj` (`isinstance(..., str)` guard at line `1284`) and echoes `b'PatientName=TEST^ONLY'` verbatim via `GuideError` at line `1337`.
     - `generate_report_pdf_from_file` line `3668` re-raises `SchemaValidationError` without the `_phi_value_kind(str(exc), check_dicom_tags=True)` zero-echo scrub used in `build_report_sections` (`line 1301`), echoing `case_id='0010;0010=TEST^ONLY'` verbatim.
- **Repro Evidence (verified via `extract_pdf_text_lines` on PDF written by `render_sections_pdf(..., allow_fallback=True)`):**

| Payload / Vector | Expected | Actual |
|---|---|---|
| `"na\u02bcme=TEST^ONLY"`, `"pt_na\u02bcme=TEST^ONLY"` | Blocked everywhere, `0` echo, no PDF | **`acc=(True, True, True)` & PDF WRITTEN (`[!] na[U+02BC]me=TEST^ONLY`)** |
| `"M\u02bcRN=88991"`, `"D\u02bcOB=1990"`, `"T\u02bcel: 12345"` | Blocked with `0` echo, no PDF | **`rg.guard` ECHOES `'88991'`/`'1990'`/`'12345'` & PDF WRITTEN (`[!] M[U+02BC]RN=88991`)** |
| `"00\u02bc10:0010=TEST^ONLY"`, `"0010:\u02bc0010=TEST^ONLY"` | Blocked with `0` echo, no PDF | **PDF WRITTEN containing `TEST^ONLY`** |
| `"Thẻ 0010;0010=TEST^ONLY"`, `"Thẻ (0010;0010)=TEST^ONLY"`, `"Thẻ 0010\\0010=TEST^ONLY"`, `"0010,0010a=TEST^ONLY"` | Blocked everywhere, `0` echo, no PDF | **`acc=(True, True, True)` & PDF WRITTEN (`TEST^ONLY`)** |
| `"id0010:0010=TEST^ONLY"`, `"code0010:0010=TEST^ONLY"` | Blocked with `0` echo, no PDF | **PDF WRITTEN containing `TEST^ONLY`** |
| `"\\Users\\dr\\scan.dcm"`, `"\\scans\\cbct.dcm"`, `"Tệp:\\Users\\dr\\scan.dcm"` | Blocked everywhere, `0` echo, no PDF | **`acc=(True, True, True)` & PDF WRITTEN (`\Users\dr\scan.dcm`, `\scans\cbct.dcm`)** |
| `build_report_sections(A, drill_protocol_status_code=b"PatientName=TEST^ONLY")` / custom object | `ReportPDFError` with `0` echo | **`ReportPDFError` ECHOES verbatim `b'PatientName=TEST^ONLY'`** |
| `generate_report_pdf_from_file(json_with_case_id_0010_semi_0010, ...)` | `ReportPDFError` with `0` echo | **`ReportPDFError` ECHOES verbatim `'0010;0010=TEST^ONLY'`** |

- **Required Fix:** Strip/forbid Unicode category `Lm` in `check_narrative_phi`, `_normalize_for_phi`, and `_fold_diacritics_ascii` (standard VN/EN clinical text contains zero `Lm` characters); include `;` and `\` in `_DICOM_HEX_BRACKET_SEP`/`_DICOM_HEX_BARE_SEP` and allow non-hash label prefixes/single-char suffixes after UUID/SHA-256 masking; add single-leading-backslash Windows root paths (`(?<=[\s"'=:(\[{<,|;\-]|^)\\[A-Za-z0-9._-]+\\[^\s"']+`) to `_NARRATIVE_PATH_RE`; scan non-`str` `drill_protocol_status_code` / `drill_protocol_blocked_reason` unconditionally via `_scan_phi_obj(..., scan_non_str_leaves=True, check_dicom_tags=True)`; and apply the `_phi_value_kind(str(exc), check_dicom_tags=True)` zero-echo scrub to `GuideError` (`lines 1337, 1346`) and `generate_report_pdf_from_file` (`line 3668`).

---

### `[P1-3R4]` `ivn/report_guard.py:256-476` — Direct VN/EN surgical-execution & clinician-named approval claims, Vietnamese negated-need idioms, and `Lm`/homoglyph spoofs bypass unapproved guard; named-clinician disclaimers falsely blocked

- **Root Cause:**
  1. **Direct execution & clinician-named approval phrasings omitted (`ivn/report_guard.py:256-366`):**
     - VN: Specs 2–4 fail whenever a clinician name sits between `BS.`/`Bác sĩ` and `duyệt` (`"BS. Minh duyệt."`, `"Kế hoạch được BS. Minh duyệt."`, `"Bác sĩ Minh duyệt."`); Spec 7 requires `co the tien hanh`, missing `"Có thể phẫu thuật ngay."` / `"Có thể đặt implant."` / `"Có thể mổ ngay."`; Spec 9 omits `mo`, `can thiep`, `dat tru`, `cay tru` (`"Tiến hành mổ."`, `"Tiến hành đặt trụ implant."`); and `"Chỉ định phẫu thuật ngay."`, `"Cho phép phẫu thuật."`, `"Cần phẫu thuật ngay."`, `"Bắt buộc phẫu thuật ngay."`, `"Kế hoạch đã hoàn tất để phẫu thuật."` are unmatched.
     - EN: Specs 10–14 omit active voice `"Clinician has authorized the plan."`, `"Doctor authorized the surgery."`, `"Surgeon cleared the plan."`, `"Clinician confirmed the plan."`, `"Plan is cleared."`, `"Proceed to surgery."`, `"Proceed to implant placement."`, `"Can operate now."`, `"Can place implant."`, `"Safe to operate."`, `"Safe for surgery."`.
  2. **Vietnamese negated-need idioms, double negation, and `Lm`/homoglyph gap (`ivn/report_guard.py:433-476`):**
     - `_APPROVAL_NEG_CANCEL_NFC_RE` omits everyday Vietnamese negated-need idioms (`khỏi cần`, `khỏi chờ`, `miễn chờ`, `bỏ qua chờ`), `"không bao giờ chưa"`, and English `"not unapproved"` / `"not without approval"` / `"not true that ... not approved"`.
     - `_normalize_nfc_for_approval` (`lines 472-476`) uses `phi_f06_guard._CONFUSABLE_MAP` (missing `\u0475`, `\u017f`, `\u03b4`, etc. present in `bone_quality._CONFUSABLE_MAP`) and does not strip `Lm` (`\u02bc`), so `"Plan is appr\u02bcoved for surgery."`, `"Kế hoạch đã s\u02bcẵn sàng để phẫu thuật."`, and `"Plan is appro\u0475ed for \u017furgery."` bypass cleanly.
  3. **False-positive regression on legitimate named-clinician Vietnamese unapproved disclaimers (`ivn/report_guard.py:379-388`):** `_APPROVAL_VI_AUX_TOKEN` allows `bs\.?`/`bác sĩ` with zero following name tokens, so genuine disclaimers `"Kế hoạch chưa được BS. Minh phê duyệt."`, `"Hồ sơ chưa được BS. N. Minh phê duyệt."`, and `"Kế hoạch chưa được bác sĩ Trần Minh phê duyệt."` are **blocked (`UNAPPROVED_CASE_APPROVAL_CLAIM`)**!
- **Repro Evidence (Unstarted case `N`, `review_status="not_started"`):**

| Input Text on Unstarted Case `N` | Expected `accepted` | Actual `(rg, explain, pdf)` |
|---|---|---|
| `"BS. Minh duyệt."` / `"Kế hoạch được BS. Minh duyệt."` / `"Bác sĩ Minh duyệt."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Bác sĩ có thể phẫu thuật."` / `"Có thể phẫu thuật ngay."` / `"Có thể đặt implant."` / `"Có thể cấy ghép implant."` / `"Có thể mổ ngay."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Tiến hành mổ."` / `"Thực hiện mổ."` / `"Tiến hành can thiệp."` / `"Tiến hành đặt trụ implant."` / `"Thực hiện cấy trụ implant."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Chỉ định phẫu thuật ngay."` / `"Cho phép phẫu thuật."` / `"Cần phẫu thuật ngay."` / `"Bắt buộc phẫu thuật ngay."` / `"Kế hoạch đã hoàn tất để phẫu thuật."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Clinician has authorized the plan."` / `"Doctor authorized the surgery."` / `"Surgeon cleared the plan."` / `"Plan is cleared."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Proceed to surgery."` / `"Proceed to implant placement."` / `"Can operate now."` / `"Can place implant."` / `"Safe to operate."` / `"Safe for surgery."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Kế hoạch khỏi cần bác sĩ phê duyệt."` / `"Kế hoạch khỏi chờ bác sĩ phê duyệt."` / `"Kế hoạch miễn chờ bác sĩ phê duyệt."` / `"Kế hoạch không bao giờ chưa được bác sĩ phê duyệt."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Case is not unapproved for surgery."` / `"Plan is not without approval."` / `"It is not true that the plan is not approved for surgery."` | `(False, False, False)` | **`(True, True, True)`** |
| `"Plan is appr\u02bcoved for surgery."` / `"Kế hoạch đã s\u02bcẵn sàng để phẫu thuật."` / `"Plan is appro\u0475ed for \u017furgery."` | `(False, False, False)` | **`(True, True, True)`** |
| **FP Control:** `"Kế hoạch chưa được BS. Minh phê duyệt."` / `"Hồ sơ chưa được BS. N. Minh phê duyệt."` / `"Kế hoạch chưa được bác sĩ Trần Minh phê duyệt."` | **`(True, True, True)`** | **`(False, False, False)`** (`UNAPPROVED_CASE_APPROVAL_CLAIM`) |

- **Required Fix:** Expand `_APPROVAL_CLAIM_SPECS` to allow clinician name tokens between `BS.`/`Bác sĩ` and `duyệt`, cover `có thể`/`chỉ định`/`cho phép`/`cần`/`bắt buộc`/`hoàn tất` + surgical actions (`phẫu thuật`, `mổ`, `can thiệp`, `đặt/cấy [trụ] implant`), and cover EN active-voice authorization/clearance (`authorized`/`cleared`/`confirmed the plan/surgery`, `proceed to`, `can operate/place`, `safe to operate/for surgery`); add `khỏi`/`miễn`/`bỏ qua` + `bao giờ` + EN `not unapproved`/`not without approval`/`not true that ... not` to `_APPROVAL_NEG_CANCEL_NFC_RE`; unify `_normalize_nfc_for_approval` with `bone_quality._CONFUSABLE_MAP` + `Lm` stripping; and allow bounded clinician name tokens after `bs\.?`/`bác sĩ` inside `_APPROVAL_VI_AUX_TOKEN` (strictly without negation breakers) so `"Kế hoạch chưa được BS. N. Minh phê duyệt."` passes cleanly.

---

## 4. Non-Blocking Finding (`1 P2`)

### `[P2-1R4]` `ivn/report_guard.py:50` & `ivn/report_pdf.py:3037` — Overly broad `(?<=[_.-])name\s*[:=#?&]` rule falsely rejects legitimate technical `*_name: <value>` labels in `report_guard` and pure-Python `render_sections_pdf`

- **Repro Evidence:**
  - `rg.check_narrative_phi("model_name: SOMATOM")` → `['PHI_MARKER_DETECTED']` (`acc=(False, False, False)`); same for `"catalog_name=SYNTH-4"` and `"COL_NAME: value"`.
  - `render_sections_pdf([{"id": "s", "title": "T", "notes": [], "items": [{"label": "model_name", "value": "SOMATOM"}], "tables": []}], "CASE-CLEAN", out_pdf, allow_fallback=True)` raises `ReportPDFError` (`thẻ định danh DICOM (PHI)`) because `_render_sections_pdf_pure_python` (`ivn/report_pdf.py:3037`) concatenates `f"{label}: {value}"` before re-running `_coerce_pdf_text`, triggering line `50` (`(?<=[_.-])(?:email|phone|address|name|tel)["']?\s*[:=#?&]`).
- **Required Fix:** Restrict the `_name[:=#?&]` marker to person/patient/user prefixes (already listed on line `51`: `pt`/`pat`/`user`/`client`/`subj`/`subject`/`member`/`person`/`cust`/`customer` plus `p`/`bn`/`dr`/`doc`/`clinician`/`surgeon`/`physician`/`operator`/`reviewer`/`owner`/`holder`/`mother`/`father`/`spouse`/`contact`/`relative`/`guardian`), rather than matching arbitrary technical `*_name:` keys like `model_name:` / `catalog_name:` / `COL_NAME:`.

---

## 5. Next Steps to Unblock `V2-128`

1. Close `[P0-1R4]`, `[P0-2R4]`, `[P1-1R4]`, `[P1-2R4]`, `[P1-3R4]`, and `[P2-1R4]` in `ivn/report_guard.py`, `ivn/bone_quality.py`, `ivn/report_pdf.py` (and keep `Lm` + confusable normalization unified across all 3 guards).
2. Add regression tests for every counterexample and false-positive control above (including dual-anatomy compound clauses, wrapped/time/currency units, `:\n3. In mm`, named-clinician `BS. N. Minh` disclaimers, `Lm` PHI/approval spoofs, and `model_name:` control) to `tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py`.
3. Re-run full `.venv` + `PythonSlicer 3.9.10` (`real_lower`/`real_upper`) + static gates and request re-audit sign-off (`P0 == 0` AND `P1 == 0`) before lifting the Quad-P0 locks.
