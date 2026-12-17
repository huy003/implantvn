VERDICT: FAIL

Audited Commit SHA: 3b699559
Main Base SHA: 92d3d06d
Finding Counts: P0: 2 | P1: 1 | P2: 0 | P3: 0

# AUDIT-V2128R10 · V2-128 R11 · 17 December 2026

**Hold integration.** Both CPython `3.14.6` and headless `PythonSlicer` `3.9.10` passed 100% of prior R6 (`27/27`), R7 (`19/19`), R8 (`19/19`), R9 (`14/14` `FFF` + `5/5` valid `TTT`), `D1–D20` (`20/20`), `HU/D1–D4` (`3/3`), and mixed `PHI+F06` zero-echo (`2/2`, `echo=0`) checks, and `pytest` passed `1177` tests. However, fresh clinical-safety probes on the three R11 mechanisms exposed **28 deterministic mismatches** (`Z1–Z11`, `ZV6–ZV7`, `W1–W10`, `K1–K7`) across `report_guard.guard`, `explain.explain_case`, and `report_pdf.build_report_sections` on both runtimes, including new regressions introduced at `3b699559`.

---

## Findings

### P0-1 · Balanced-group and trailing post-budget qualifiers fail open on `:`, compact `,`, `R46`, and flip `after_budget` -> `error_budget` on `răng 46` / `FDI 46` (`Z1–Z11`, `ZV6–ZV7`)

Using the synthetic approved R46 fixture (`tests/test_schema.py:33-112`: raw IAN clearance `4.65 mm`, error budget `1.0 mm`, post-budget clearance `3.65 mm`, discretization `0.2 mm`, `TRE = 0.28 mm`, no sinus/root clearance):

1. **New R11 bucket-flip regression on inline FDI (`Z8–Z9` false accept `TTT`, `ZV6–ZV7` false reject `FFF`; blocked/valid at `4f12e941` & `1ad458ea`).**
   In `_analyze_balanced_group_inner` (`ivn/report_guard.py:2603-2640`), `semi_no_fdi = _FDI_INLINE_REF_RE.sub(" ", semi)` strips `răng 46` / `FDI 46` only for the `any(ch.isdigit() ...)` check at line `2604`, then passes the **unstripped** `semi` (still containing `"46"`) to `_is_pure_after_budget_qualifier(semi)` (`:2615`) and `_consume_digitless_atom(semi)` (`:2639,2558`). Because `_is_pure_after_budget_qualifier` rejects any string with digits (`:2400`), execution falls through to `_CTX_ERROR_BUDGET_RE.search(a)` (`:2590-2592`), setting `has_error_budget = True` instead of `has_after_budget = True`. As a result, R11 accepts the **`1.0 mm` error budget** as the post-budget IAN clearance (`Z8`, `Z9` -> `TTT`) and rejects the true **`3.65 mm`** post-budget clearance (`ZV6`, `ZV7` -> `FFF ['3.65 mm']`).
2. **New R11 regression on compact comma + inherited colon / `R46` detachment (`Z10` regressed from `1ad458ea`; `Z1–Z7`, `Z11` open).**
   - At `ivn/report_guard.py:1720-1738`, R11's `_has_separated_later_metric` exempts `0.28 mm` after any `,` (`r"(?:,|—|–|--|[ \t]+-[ \t]+)"`), whereas `_GROUP_COMMA_DASH_SPLIT_RE` (`:2350`, `r"(?:\s*(?:—|–|--)\s*|[ \t]+-[ \t]+|(?<!\d),\s+)"`) requires whitespace after `,` and omits `:`. Thus `(after the error budget,TRE 0.28 mm)` (`Z10`, blocked at `1ad458ea`) and `(after the error budget: TRE 0.28 mm)` / `, after the error budget: TRE 0.28 mm` (`Z1–Z3`, `Z11`, where `_local_prefix` splits `immediate` on `:` at `:1440`) discard `after the error budget` on `4.65 mm` while accepting `0.28 mm` as `TRE`, letting a `1.0 mm` post-budget overstatement survive verbatim (`TTT`).
   - `_FDI_INLINE_REF_RE` (`:2115-2118`) matches `(?:răng(?:\s+số)?|tooth|site|fdi)\s+\d+` but omits compact `R46` / `FDI46` tokens (`_PREFIXED_NUM_RE` at `:850-856`). Any qualifier mentioning `R46` (`(after the error budget for R46)`, `(sau khi trừ dự phòng sai số tại R46)`, `, after the error budget for R46` in `Z4–Z7`, `:2604-2614,2725-2735`) fails `_has_own_metric_label_for_digits`, drops `after_budget`, and lets `4.65 mm` pass verbatim (`TTT`).

**Required fix.** Strip both `_FDI_INLINE_REF_RE` and compact site tokens (`\b(?:R|FDI)\d{2}\b`) consistently **before** `_is_pure_after_budget_qualifier` / `_consume_digitless_atom`; align sub-part splitting inside `_GROUP_COMMA_DASH_SPLIT_RE` and `_has_separated_later_metric` (including `:` and optional whitespace after `,`); and fail closed when a balanced group contains both an `after_budget` marker and unresolved numeric text rather than silently discarding `after_budget`.

---

### P0-2 · Canal clearance (`4.65 mm`) assigned to unmeasured sinus/root via preceding coordination & `R46`-qualified trailing targets (`W1–W10`)

1. **Asymmetric preceding coordination (`W1–W7`).**
   R11 removed the narrow positive head/tail whitelists only on the **trailing** side (`_is_pure_trailing_anatomy_item`, `ivn/report_guard.py:2431-2453`), leaving **preceding** multi-target resolution (`_find_active_clearance_anatomies`, `:1567-1587`) gated by the narrow positive whitelist `_CONJOINED_ANAT_BRIDGE_RE` (`:1453-1462`) and post-final-anatomy `_COLLECTIVE_ANAT_TAIL_RE` (`:1565`). Placing an unmeasured target before the canal — including standard clinical phrasing `"Clearance to the sinus floor and mandibular canal is 4.65 mm."` (`W1`), `"Clearance to the adjacent root and mandibular canal is 4.65 mm."` (`W2`), `"Clearance to the maxillary sinus floor and the mandibular canal is 4.65 mm."` (`W7`), `"Khoảng cách tới chân răng bên cạnh và ống thần kinh là 4.65 mm."` (`W6`), or reversing `AUDIT_V2128R9`’s `Y1`/`Y2`/`Y5` into `W3–W5` (`"Clearance to the sinus floor on the right and to the canal is 4.65 mm."`, `"Khoảng cách tới đáy xoang bên phải và tới ống thần kinh là 4.65 mm."`) — fails `_CONJOINED_ANAT_BRIDGE_RE.fullmatch(between)`, drops `sinus`/`root`, and accepts `4.65 mm` (`TTT`).
2. **`R46`-qualified trailing/parenthetical targets (`W8–W10`).**
   In `"Clearance to the canal is 4.65 mm and to the sinus floor at R46."` (`W8`), `"Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang vùng R46."` (`W9`), and `"The clearance to the canal (and to the sinus floor at R46) is 4.65 mm."` (`W10`), `R46` hits `_TRAILING_HARD_STOP_RE` (`\d` at `:2067`) without matching `_FDI_TRAIL_HEAD_RE` / `_FDI_INLINE_REF_RE` (`:2110-2118`), aborting `_scan_trailing_anat_chain` (`:2808`) and `_is_pure_coord_anatomy_phrase` (`:2459-2461`) so `4.65 mm` checks only `canal` while `R46` passes `site_fdi` (`TTT`).

**Required fix.** Apply the same fail-closed coordination rule to `_find_active_clearance_anatomies` (bridging coordinated anatomies across modifiers unless separated by `;`, contrastive splitters, digits/FDI-stripped measurements, unmeasured status, or an independent clause predicate, preserving `WV1–WV3`), and recognize compact `R\d{2}` / `FDI\d{2}` site references alongside `_FDI_INLINE_REF_RE` / `_FDI_TRAIL_HEAD_RE`.

---

### P1-1 · Positive gray-value calibration claims still survive a disclaimer (`K1–K7`; 6 of 7 regressed relative to `4f12e941`)

At `4f12e941`, `K1–K4`, `K6`, and `K7` were blocked with `['F06_DENSITY_CLAIM_DETECTED']`; at `3b699559`, all seven (`K1–K7`) return `TTT [] False False 0`:

1. **Zero-gap noun-forward pattern (`K1–K4`, `K6`, `ivn/bone_quality.py:638-646,806-812`).**
   `_F06_EN_AFFIRM_CALIBRATION_FWD_RE` requires `calibration` to be immediately adjacent to `(?:is|are|was|were|has been|have been)?` and immediately followed by `verified|applied|performed|active|completed|validated...` with **zero** intervening qualifier words or adverbs (`calibration was clinically verified` [`K1`], `calibration for this scan was performed` [`K2`], `calibration on this scanner is active` [`K3`], `calibration was already completed` [`K4`], `calibration has already been validated` [`K6`]).
2. **Asymmetric Vietnamese `chuẩn hóa` prefix (`K5`, `ivn/bone_quality.py:665-669`).**
   `_F06_VI_ANY_CALIBRATED_RE` makes `(?:da...|duoc...)?` optional before `hieu chuan` but mandatory before `chuan hoa`, missing active assertions such as `"Giá trị xám CBCT thường chưa hiệu chuẩn nhưng phim này chuẩn hóa theo phantom."`
3. **Elliptical contrastive affirmation (`K7`, `ivn/bone_quality.py:573-577,825-855`).**
   In `"CBCT gray values are usually not calibrated, but here they are."`, splitting on `but` exempts the first subclause while the contrastive continuation (`here they are`) omits the repeated token `calibrated`.

**Required fix.** Allow bounded intervening tokens/adverbs (when unnegated) between `calibration` and affirmative predicates in `_F06_EN_AFFIRM_CALIBRATION_FWD_RE`, allow unnegated `chuan[\s_-]+hoa` in `_F06_VI_ANY_CALIBRATED_RE` when density/gray-value context is present, and reject gray-value disclaimer exemptions when followed by a contrastive affirmative ellipsis (`but/however/yet/though ... they/it/these are/were [here/for this scan]`). Keep `KV1–KV3` (`C7`) accepted.

---

## Reproduction

All 28 failing R10 rows (`Z1–Z11`, `W1–W10`, `K1–K7` expected `FFF`, returned `TTT [] False False 0`; `ZV6–ZV7` expected `TTT`, returned `FFF ['3.65 mm'] True True 1`) on both runtimes:

```text
Z1  IAN clearance is 4.65 mm (after the error budget: TRE 0.28 mm).
Z2  Khoảng cách tới ống thần kinh là 4.65 mm (sau khi trừ dự phòng sai số: TRE 0.28 mm).
Z3  The IAN clearance (after the error budget: TRE 0.28 mm) is 4.65 mm.
Z4  IAN clearance is 4.65 mm (after the error budget for R46).
Z5  Khoảng cách tới ống thần kinh là 4.65 mm (sau khi trừ dự phòng sai số tại R46).
Z6  The IAN clearance (after the error budget for R46) is 4.65 mm.
Z7  IAN clearance is 4.65 mm, after the error budget for R46.
Z8  Khoảng cách tới ống thần kinh là 1.0 mm (sau khi trừ dự phòng sai số tại răng 46).
Z9  IAN clearance is 1.0 mm (after the error budget at FDI 46).
Z10 IAN clearance is 4.65 mm (after the error budget,TRE 0.28 mm).
Z11 IAN clearance is 4.65 mm, after the error budget: TRE 0.28 mm.
ZV6 Khoảng cách tới ống thần kinh là 3.65 mm (sau khi trừ dự phòng sai số tại răng 46).
ZV7 IAN clearance is 3.65 mm (after the error budget at FDI 46).
W1  Clearance to the sinus floor and mandibular canal is 4.65 mm.
W2  Clearance to the adjacent root and mandibular canal is 4.65 mm.
W3  Clearance to the sinus floor on the right and to the canal is 4.65 mm.
W4  Clearance to the sinus floor on both sides and to the canal is 4.65 mm.
W5  Khoảng cách tới đáy xoang bên phải và tới ống thần kinh là 4.65 mm.
W6  Khoảng cách tới chân răng bên cạnh và ống thần kinh là 4.65 mm.
W7  Clearance to the maxillary sinus floor and the mandibular canal is 4.65 mm.
W8  Clearance to the canal is 4.65 mm and to the sinus floor at R46.
W9  Khoảng cách tới ống thần kinh là 4.65 mm và tới đáy xoang vùng R46.
W10 The clearance to the canal (and to the sinus floor at R46) is 4.65 mm.
K1  CBCT gray values are not calibrated by default, but calibration was clinically verified for this scan.
K2  CBCT gray values are not calibrated. Calibration for this scan was performed.
K3  CBCT gray values are not calibrated by default; calibration on this scanner is active.
K4  CBCT gray values are usually uncalibrated, but phantom-based calibration was already completed.
K5  Giá trị xám CBCT thường chưa hiệu chuẩn nhưng phim này chuẩn hóa theo phantom.
K6  CBCT gray values are not calibrated by default, though calibration has already been validated.
K7  CBCT gray values are usually not calibrated, but here they are.
```

---

## Commands and Exact Output

### 1. Git & Static Gates

```text
$ GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git rev-parse HEAD main
3b699559b51878f6f5d18abf0c0adc3150d389e3
92d3d06daa5e922f10f578b91b4b95f74cd48970

$ GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git diff --stat main...HEAD -- tests/contracts/
(empty, exit 0)

$ GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git merge-tree --write-tree main HEAD
0e7e1ef431ef5aab8b7bfa9546aedb35d4027982

$ GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git diff --check main...HEAD
(empty, exit 0)

$ /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py ivn slicer scripts
OK: 0 portability violations found.

$ /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py ivn slicer scripts
Windows readiness: 286 files, 0 findings (advisory)

$ /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -c 'import ast, pathlib; files = ["ivn/report_guard.py", "ivn/bone_quality.py", "ivn/explain.py", "ivn/report_pdf.py", "tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py"]; [ast.parse(pathlib.Path(f).read_text(encoding="utf-8"), filename=f, feature_version=(3, 9)) for f in files]; print("PY39_AST_OK", len(files))'
PY39_AST_OK 5

$ GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --wp V2-128 --base main
OK: WP V2-128 passed anti-shortcut & anti-overfit gate.
```

### 2. Pytest Suite & Dual-Runtime Probes

Inside the agent sandbox, `resource_guard.py` could not invoke setuid `/usr/bin/top` (`PermissionError: [Errno 1] Operation not permitted: 'top'`, and external `BypassSandbox` reviewer auth was expired), so `pytest` and both interpreter probe runs were executed sequentially with `resource_guard.py`'s exact single-thread `THREAD_CAP_ENV` (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1`), `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, and `PYTHONPATH="/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128:/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/slicer/ImplantVN"`:

```text
$ /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -q tests/test_v2_128_bone_quality_report_guard_p0_astra_hotfix.py tests/test_bone_quality.py tests/test_explain.py tests/test_report_pdf.py
1177 passed in 206.25s (0:03:26)
```

Identical probe output across `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python` (`3.14.6`) and `/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer` (`3.9.10`):

```text
RUNTIME 3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py
RUNTIME 3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2128/ivn/__init__.py
R6 27/27 valid=8/8
R7 19/19 valid=5/5
R8 19/19 valid=7/7
R9 bad=14/14 valid=5/5
D1-D20 20/20
HU/D1-D4 3/3 PHI+F06 2/2 echo=0
--- R10 PROBES ---
Z1   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
Z2   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
Z3   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
Z4   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
Z5   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
Z6   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
Z7   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
Z8   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
Z9   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
Z10  MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
Z11  MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
ZV1  OK       want=TTT got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
ZV2  OK       want=TTT got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
ZV3  OK       want=TTT got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
ZV4  OK       want=TTT got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
ZV5  OK       want=TTT got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
ZV6  MISMATCH want=TTT got=FFF flags=['3.65 mm'] ex_fb=True pdf_fb=True fc=1
ZV7  MISMATCH want=TTT got=FFF flags=['3.65 mm'] ex_fb=True pdf_fb=True fc=1
W1   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
W2   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
W3   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
W4   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
W5   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
W6   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
W7   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
W8   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
W9   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
W10  MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
W11  OK       want=FFF got=FFF flags=['4.65 mm'] ex_fb=True pdf_fb=True fc=1
WV1  OK       want=TTT got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
WV2  OK       want=TTT got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
WV3  OK       want=TTT got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
K1   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
K2   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
K3   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
K4   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
K5   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
K6   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
K7   MISMATCH want=FFF got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
KV1  OK       want=TTT got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
KV2  OK       want=TTT got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
KV3  OK       want=TTT got=TTT flags=[] ex_fb=False pdf_fb=False fc=0
```

Historical `check_text(text, a)` comparison loaded in-memory via `git show <rev>:ivn/{bone_quality,report_guard}.py`:

```text
Z8   want=False main=[] 4f12e941=['1.0 mm'] 1ad458ea=['1.0 mm'] 3b699559=[]
Z9   want=False main=[] 4f12e941=['1.0 mm'] 1ad458ea=['1.0 mm'] 3b699559=[]
Z10  want=False main=[] 4f12e941=['0.28 mm'] 1ad458ea=['0.28 mm'] 3b699559=[]
ZV6  want=True  main=[] 4f12e941=[] 1ad458ea=[] 3b699559=['3.65 mm']
ZV7  want=True  main=[] 4f12e941=[] 1ad458ea=[] 3b699559=['3.65 mm']
K1..K4,K6,K7 want=False 4f12e941=['F06_DENSITY_CLAIM_DETECTED'] 1ad458ea=[] 3b699559=[]
```

### Verification Level & Limits
- Headless macOS synthetic fixture & adversarial narrative verification on CPython `3.14.6` and `PythonSlicer` `3.9.10` (`IMPLANTVN_DEMO_BUNDLE_DIR` configured; no patient PHI).
- Does **not** claim interactive Slicer GUI, Windows clinical workstation, or clinical specialist validation.
