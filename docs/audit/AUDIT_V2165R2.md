VERDICT: FAIL
Audited Commit SHA: `43e679ad` (`team/AUDIT-V2165` / `V2-165 R3`) · Main Base SHA: `0ec9af4b` (branch base `5ddaa392`) · Auditor: Independent Opposite-Model Security Re-Auditor
Finding Counts: `P0: 2 | P1: 3 | P2: 3 | P3: 4`

## Executive Verdict
- **FAIL — Blocking `P0` (2) and `P1` (3) findings remain in `scripts/collect_logs.py` ONLY.**
- **All 7 Round-2 findings (`2 P0 · 2 P1 · 3 P2`) from `docs/audit/AUDIT_V2165R.md` pass their exact Round-2 repros:**
  - `R2 P0-1` (single-line path+PHI regression, unquoted/double-quoted `Dr O'Connor` / `Doctors' Clinic`, `file://` URIs): **R2 repros CLOSED** (PHI regexes now run before paths at `L806-808`).
  - `R2 P0-2` (Windows UTF-8 BOM JSON & PowerShell UTF-16LE/BE/UTF-32 logs + NUL guard): **R2 repros CLOSED** (`_decode_text_bytes` handles BOM/BOM-less UTF-16/UTF-32 and UTF-8 BOM JSON).
  - `R2 P1-1` (dot-separated & suffix/BN/camel PHI filenames + `R2 P3-5` `scan.dcm .txt` & PHI git branch): **R2 repros CLOSED**.
  - `R2 P1-2` (escaped quotes `\"`, comma/apostrophe names, VN phones, `Address:`, `OtherPatientNames:`, `(0010,0010) = ...`, XML `<PatientName>`, `home_address`/`mobile_phone`, `adobe_version` FP): **R2 repros CLOSED**.
  - `R2 P2-1` (`scripts/ivn_setup_clinic.py` unquoted apostrophe in `SetupError`/`ValueError` & `file://` URIs): **CLOSED** (minor single-quoted residual tracked as `P2-1`).
  - `R2 P2-2` (`scripts/collect_logs.py` symlinked default `out_dir`): **CLOSED** (symlinked `repo/logs`, explicit `--out`, `repo_root`, pre-existing symlinked `zip_path`, and `..` all fail closed with `0` bytes written).
  - `R2 P2-3` (`scripts/check_l6_data_readiness.py` `_load_margin_points_and_params` strict JSON): **CLOSED** (routes through `_read_strict_json(path, allow_list=True)`, rejecting top-level & nested duplicate keys, `NaN`, `Infinity`, `-Infinity`, and `1e999`).
- **Why R3 FAILS (`2 P0 · 3 P1` in `scripts/collect_logs.py`):**
  1. **`P0-1` (macOS APFS Firmlink & Single-Quoted/Special Path Leaks):** `/System/Volumes/Data/Users/alice/My Clinic/NGUYEN_VAN_A/scan.dcm` (unquoted, double-quoted, and single-quoted) passes through **0% redacted** (`/Applications/` and `/Library/` too); Python `OSError`/traceback single-quoted paths with escaped or possessive+space apostrophes (`'/Users/Dr O\'Connor/NGUYEN_VAN_A/scan.dcm'`, `'C:\Users\Doctors' Clinic\NGUYEN_VAN_A\scan.log'`) truncate and leak the patient tail; unquoted `[2026]`/`{GUID}`/`.old ` dirs and `, `/` - ` extensionless leaves also leak.
  2. **`P0-2` (R3 Regression — Quadratic $O(N^2)$ ReDoS Hang in `_XML_ELEMENT_RE` + Unbounded File Read):** Every unclosed `<...>` token (`<module>`, `<lambda>`, `<class 'dict'>`, `<vtkmodules...>`, `<USER_HOME>`) triggers a `(?s)` scan to EOF. A normal **144 KB** Python traceback takes **`8.667s`** and a **145 KB** Slicer/VTK log takes **`8.084s`** (~`400s` / >6.5 min on a 1 MB log; indefinite freeze on multi-MB logs, with no file-size cap in `_read_decoded_text`).
  3. **`P1-1` (Non-NUL Binary & Invalid UTF-8 / Windows CP1252/CP1258 PHI Bypass):** `_decode_text_bytes` skips `_is_mostly_text_chars` on UTF-8, UTF-8-BOM, UTF-16-BOM, and UTF-32-BOM branches. Raw non-NUL binary blobs and UTF-16LE-BOM control garbage are bundled into the zip, and legacy Windows single-byte Vietnamese logs (`b"B\xeanh nh\xe2n: Nguy\xean Van A\n"`) decode with `\ufffd` (`errors="replace"`), defeating `_PHI_KV_RE` and leaking the patient name verbatim into the zip.
  4. **`P1-2` (DICOM/Clinical Text & Unicode PHI Scrubbing Gaps):** Unparenthesized DICOM tags (`0010,0010: NGUYEN^VAN^A`, `00100010: NGUYEN^VAN^A`), bracketed quoted lists (`PatientName: ["NGUYEN", "VAN A"]`), Python dict `repr()`, multi-JSON lines, type-annotated traceback assignments (`patient_name: str = "NGUYEN VAN A"`), and Unicode NBSP/curly-apostrophe/en-dash/fullwidth/Cyrillic-homoglyph/zero-width variants leak unredacted.
  5. **`P1-3` (Multi-Level PHI Container Leak, Extended PHI Filenames & Windows-Illegal Zip Member Chars):** 2+ levels under `patient/` (`logs/patient/2026/NGUYEN_VAN_A/app.log`) leak `NGUYEN_VAN_A` in zip namelist, `manifest.json`, and stdout; `logs/Address:NGUYEN/app.log` writes Windows-illegal zip member `extra/logs/Address:<REDACTED_PHI>/app.log`; `FullName_NGUYEN_VAN_A.log` / `Address_123_Le_Loi.log` / `Phone_NGUYEN.log` / `0010_0010_NGUYEN.log` leak verbatim.
- **Codebase state:** Strictly read-only on all code/tests/scripts; only `docs/audit/AUDIT_V2165R2.md` created; `0` temp scripts left behind; no commit/merge/push.

## Verification & Dual-Runtime Summary
- **`.venv` Pytest Suites (PASS — `253/253`):**
  - `resource_guard.py --kind python --wait -- .venv/bin/python -m pytest -q -n 2 tests/test_v2_165_windows_packaging_release_gate_and_security_p0_hotfix.py tests/test_collect_logs.py` -> **`45 passed in 3.76s`** (`39` V2-165 + `6` collect_logs, including live `git init` test).
  - `resource_guard.py --kind python --wait -- .venv/bin/python -m pytest -q -n 2 tests/test_portability.py tests/test_v2_18_scripts_regression.py tests/test_v2_26_launcher.py tests/test_v2_55_studio_shell_and_windows_hardening.py` -> **`208 passed in 13.39s`**.
- **Headless `PythonSlicer 3.9.10` (`~/Applications/Slicer.app/Contents/bin/PythonSlicer`) (PASS on imports/R2 closures; confirms R3 findings):**
  - Imported `scripts.collect_logs`, `scripts.ivn_setup_clinic`, `scripts.check_l6_data_readiness`, `scripts.clinic_preflight`, `scripts.workstation_check`, `scripts.windows_smoke_bundle` cleanly under Python `3.9.10`.
  - Confirmed `clinic_preflight._bundle_state` returns `ready` on both `real_lower` and `real_upper`; confirmed R2 closures & L6 strict `NaN` rejection; confirmed `P0-1` and `P1-2` repros identically on Python `3.9.10`.
- **Static & AST Gates (PASS):**
  - `scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.` (exit `0`).
  - `scripts/check_windows_readiness.py --strict ivn slicer scripts` -> `Windows readiness: 274 files, 0 findings (strict)` (exit `0`).
  - `scripts/run_release_gate.py --quick --json` -> `{"ok": true, ...}` (exit `0`).
  - `git diff --check e2fac4e0~1..43e679ad` -> clean (0 whitespace errors).
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) across all 11 modified `.py` files -> **`11/11 PASS`**.

## Round-2 Finding Closure Matrix (`docs/audit/AUDIT_V2165R.md`)
| R2 ID | Target | R3 Status | Verification Summary |
|---|---|---|---|
| `P0-1` | `scripts/collect_logs.py` path+PHI, apostrophe, `file://` | **R2 Repros CLOSED / New Path Leaks (`P0-1`)** | All 11 R2 repros pass; however macOS APFS firmlink paths (`/System/Volumes/Data/Users/...`), single-quoted escaped/possessive+space apostrophes, and `[2026]`/`.old `/`, ` paths still leak. |
| `P0-2` | `scripts/collect_logs.py` UTF-8 BOM JSON & UTF-16LE | **R2 Repros CLOSED / Residual Encoding (`P1-1`)** | UTF-8 BOM JSON, UTF-16LE/BE, BOM-less UTF-16, UTF-32LE, and NUL-byte binaries pass; however non-NUL binary, UTF-16-BOM control garbage, and invalid UTF-8/CP1252 Vietnamese logs bypass fail-closed rejection. |
| `P1-1` | `scripts/collect_logs.py` dot/suffix/BN/camel filenames | **R2 Repros CLOSED / Residual Container (`P1-3`)** | All R2 repros + `scan.dcm .txt` + `patient/NGUYEN_VAN_A` branch pass; however 2+ levels under `patient/`, `Address:NGUYEN` dir -> Windows-illegal zip member, and `FullName_`/`Address_`/`Phone_`/`0010_0010_` filenames leak. |
| `P1-2` | `scripts/collect_logs.py` clinical text & JSON PHI | **R2 Repros CLOSED / Residual Gaps (`P1-2`)** | All R2 repros pass (`adobe_version`/`ip_address` preserved, F06 HU strings preserved); however unparenthesized `0010,0010`/`00100010`, bracketed lists, multi-JSON/Python dict lines, type-annotated tracebacks, and Unicode punctuation/homoglyphs leak. |
| `P2-1` | `scripts/ivn_setup_clinic.py` apostrophe & `file://` | **CLOSED** | All R2 repros + `/System/Volumes/Data/Users/...` + NFD Vietnamese + `OSError.filename2` pass; minor single-quoted residual logged as `P2-1`. |
| `P2-2` | `scripts/collect_logs.py` symlinked default `out_dir` | **CLOSED** | Rejects symlinked `repo/logs`, explicit `--out`, `repo_root`, pre-existing symlinked `zip_path`, and `..` fail-closed (`0` bytes written). |
| `P2-3` | `scripts/check_l6_data_readiness.py` `margin_points.json` | **CLOSED** | `_load_margin_points_and_params` enforces `_read_strict_json(path, allow_list=True)` (top-level/nested duplicate keys, `NaN`/`Inf`/`1e999` rejected; UTF-8 BOM list accepted). |

## Blocking Findings (`P0`: 2, `P1`: 3)

### `P0-1` — `scripts/collect_logs.py:68-90, 110, 127-136, 152-203, 226-254` (macOS APFS Firmlink Paths `/System/Volumes/Data/Users/...`, Single-Quoted Escaped/Possessive Apostrophe Paths & Special-Char Unquoted Paths Leak Verbatim)
- **Root cause:**
  1. `System`, `Applications`, and `Library` are missing from `_POSIX_SCRUB_ROOTS` (`L69-90`), and `_HOME_PATH_RE` (`L231`) / `_POSIX_PATIENT_PATH_RE` (`L249`) use negative lookbehind `(?<![A-Za-z0-9_.\u00C0-\u1EFF:/])`, which blocks matching `/Users/` or `/Volumes/` inside macOS APFS firmlink paths `/System/Volumes/Data/Users/...` (and `_QUOTED_HOME_PATH_RE` / `_SQUOTED_HOME_PATH_RE` only anchor immediately after `"`/`'`).
  2. `_SQUOTED_BODY_PAT` (`L178`) neither recognizes backslash-escaped apostrophes (`\'`, emitted by Python `OSError`/`repr()`) nor permits possessive apostrophe + space (`Doctors' Clinic`, unlike `_APOSTROPHE_IN_PATH` at `L93`).
  3. `_QUOTED_BODY_PAT` (`L152`) aborts on `: ` inside quoted paths; `_PATH_SEG_ATOM` (`L97`) excludes `]`/`}` (truncating `[2026]`/`{GUID}`); `_INTERM_SEG_ATOM` (`L110`) aborts on dir tokens containing a known extension followed by space (`.old `, `.app `, `.db `); `_LEAF_PLAIN_NO_SPACE` (`L128-132`) truncates extensionless leaves at `, `, ` - `, or `#`.
- **Exact Repro (confirmed on `.venv` & `PythonSlicer 3.9.10`):**
  - `collect_logs.sanitize_text("/System/Volumes/Data/Users/alice/My Clinic/NGUYEN_VAN_A/scan.dcm")` -> **`'/System/Volumes/Data/Users/alice/My Clinic/NGUYEN_VAN_A/scan.dcm'`** (0% redacted).
  - `collect_logs.sanitize_text('File "/System/Volumes/Data/Users/alice/My Clinic/NGUYEN_VAN_A/run.py", line 10')` -> **unchanged** (0% redacted).
  - `collect_logs.sanitize_text("Error: '/System/Volumes/Data/Users/alice/My Clinic/NGUYEN_VAN_A/run.py'")` -> **unchanged** (0% redacted).
  - `collect_logs.sanitize_text("/Applications/ImplantVN/NGUYEN_VAN_A/scan.log")` -> **unchanged**; `"/Library/Application Support/ImplantVN/NGUYEN_VAN_A/scan.log"` -> **unchanged**.
  - `collect_logs.sanitize_text("FileNotFoundError: [Errno 2] No such file or directory: '/Users/Dr O\\'Connor/NGUYEN_VAN_A/scan.dcm'")` -> **`"FileNotFoundError: [Errno 2] No such file or directory: '<USER_HOME>'Connor/NGUYEN_VAN_A/scan.dcm'"`** (**LEAKS `Connor/NGUYEN_VAN_A/scan.dcm`**).
  - `collect_logs.sanitize_text(r"Err 'C:\Users\Doctors' Clinic\NGUYEN_VAN_A\scan.log'")` -> **`"Err '<USER_HOME>' Clinic\\NGUYEN_VAN_A\\scan.log'"`** (**LEAKS `Clinic\NGUYEN_VAN_A\scan.log`**).
  - `collect_logs.sanitize_text(r"C:\Users\alice\Cases [2026]\NGUYEN_VAN_A\scan.dcm")` -> **`'<USER_HOME>]\\NGUYEN_VAN_A\\scan.dcm'`** (**LEAKS**).
  - `collect_logs.sanitize_text(r"C:\Users\alice\backup.old 2026\NGUYEN_VAN_A\scan.log")` -> **`'<USER_HOME> 2026\\NGUYEN_VAN_A\\scan.log'`** (**LEAKS**).
  - `collect_logs.sanitize_text("/Users/alice/NGUYEN, VAN A")` -> **`'<USER_HOME>, VAN A'`**; `r"C:\Users\alice\Case 1 - NGUYEN VAN A"` -> **`'<USER_HOME> - NGUYEN VAN A'`** (**LEAKS**).
- **Required Fix:** Support `/System/Volumes/Data/(?:Users|home)/...` as `<USER_HOME>` (quoted & unquoted) and add `System`, `Applications`, `Library` to `_POSIX_SCRUB_ROOTS`; handle `\\'` and possessive `' ` before `/` or `\` in `_SQUOTED_BODY_PAT`; allow balanced `[...]`/`{...}` in path segments and avoid splitting intermediate directory segments at `.old `/`.app `/`.db ` when another path separator follows on the same line.

### `P0-2` — `scripts/collect_logs.py:321-325, 731-741, 806, 1264-1269` (R3 Regression: Quadratic $O(N^2)$ ReDoS Hang in `_XML_ELEMENT_RE` on Standard Python Tracebacks & Slicer/VTK Logs + Unbounded File Read)
- **Root cause:**
  1. `_XML_ELEMENT_RE` (`L321-325`) compiles `(?s)<\s*(?P<open>...)>(?P<body>(?:(?!</\s*...(?P=tag)\s*>).)*?)(?P<close>...)` and runs over the full file string at `L806`. Every unclosed `<...>` token ubiquitous in normal Python/pytest/Slicer/VTK logs (`<module>`, `<lambda>`, `<listcomp>`, `<class 'dict'>`, `<vtkmodules... at 0x...>`, `<USER_HOME>`, `<REDACTED_PHI>`) scans character-by-character to EOF looking for `</tag>`, causing exact $O(N^2)$ runtime.
  2. `_read_decoded_text` (`L1264-1269`) reads entire files via `path.read_bytes()` with no maximum byte cap, amplifying the hang/OOM on multi-MB diagnostic logs.
- **Exact Repro (measured on Apple Silicon, `.venv` Python):**
  - Standard Python traceback (`tb_chunk = '  File "/Users/alice/app.py", line 10, in <module>\n    x = <class \'dict\'>\n'`):
    - `200` chunks (`14 KB`): `0.095s`
    - `500` chunks (`36 KB`): `0.575s`
    - `1000` chunks (`74 KB`): `2.220s` (profiled: `_XML_ELEMENT_RE = 2.2197s`, all other 17 passes combined `< 0.04s`)
    - `2000` chunks (`144 KB`): **`8.667s`** (4x slower for 2x size -> ~`438s` / >7 min on a 1 MB traceback)
  - Realistic Slicer/VTK log (`"[INFO] ... <vtkmodules.vtkCommonDataModel.vtkPolyData at 0x7f8a5678> in <module> via <lambda>\n"`):
    - `200` lines (`29 KB`): `0.307s` · `500` lines (`72 KB`): `1.748s` · `1000` lines (`145 KB`): **`8.084s`**
  - Re-sanitizing `500` lines (`25 KB`) containing `<USER_HOME>` and `<REDACTED_PHI>`: `0.495s`.
- **Required Fix:** Replace global `(?s)` unanchored `<tag>...</tag>` scanning with a bounded linear-time pass (e.g., match only when `</` actually exists in `text`, restrict the opening tag pattern to PHI/DICOM/XML tag names or scan with an explicit closing-tag index / bounded window without catastrophic lookahead, and enforce a sensible max-file-size cap or tail-truncation guard in `_read_decoded_text`).

### `P1-1` — `scripts/collect_logs.py:1193-1261` (Non-NUL Binary Blobs, UTF-16-BOM Control Garbage & Invalid UTF-8 / Windows CP1252/CP1258 Logs Bypass Fail-Closed Binary Rejection & Leak PHI)
- **Root cause:** `_decode_text_bytes` (`L1193-1261`) only invokes `_is_mostly_text_chars(text)` inside the BOM-less UTF-16/UTF-32 heuristic branch (`L1219, 1226, 1241, 1248`). The UTF-8 (`L1255`), UTF-8-BOM (`L1207`), UTF-16-BOM (`L1203-1205`), and UTF-32-BOM (`L1199-1201`) branches use `errors="replace"` and only check `"\x00" in text` (`L1259`), allowing non-NUL binary files and corrupted invalid-UTF-8 logs into the archive.
- **Exact Repro (confirmed via `build_bundle`):**
  - `(repo / "logs" / "bin_nonul.log").write_bytes(bytes(range(1, 256)) * 4)` -> **included** in zip as `extra/logs/bin_nonul.log` (`2068` bytes of `\x01..\x1f` + `\ufffd`) instead of `binary_or_nul_rejected`.
  - `(repo / "logs" / "utf16_garbage.log").write_bytes(b"\xff\xfe" + b"\x01\x00\x02\x00\x03\x00" * 50)` -> **included** in zip as `extra/logs/utf16_garbage.log` (`150` bytes of control chars).
  - `(repo / "logs" / "cp1252_phi.log").write_bytes("B\xeanh nh\xe2n: Nguy\xean Van A\n".encode("latin1"))` -> decoded as `'B\ufffdnh nh\ufffdn: Nguy\ufffdn Van A\n'`, bypassing `_PHI_KV_RE` and **bundled verbatim into `extra/logs/cp1252_phi.log`** (**LEAKS `Van A` / `Nguy\ufffdn Van A`**).
- **Required Fix:** Enforce `_is_mostly_text_chars(text)` across ALL decoded branches in `_decode_text_bytes`, and fail closed (`return None` -> `binary_or_nul_rejected`) when raw bytes fail strict UTF-8 / BOM-declared decoding (or contain invalid byte sequences that would inject `\ufffd` and break PHI matching).

### `P1-2` — `scripts/collect_logs.py:258-320, 448-456, 769-796, 800, 855` (Clinical/DICOM Text & Unicode PHI Scrubbing Gaps: Unparenthesized `0010,0010`/`00100010`, Bracketed Lists, Multi-JSON/Python Dict Lines, Type-Annotated Tracebacks & Unicode Punctuation/Homoglyphs)
- **Root cause & Exact Repro (all confirmed `LEAK` on `.venv` and `PythonSlicer 3.9.10`):**
  1. **Unparenthesized DICOM tags (`L258-267` vs `L329-330`):** `_DICOM_PATIENT_TAG_RE` requires `(...)` or `|`, unlike `_PHI_JSON_KEY_EXACT_RE`:
     - `sanitize_text("0010,0010: NGUYEN^VAN^A")` -> unchanged (**100% LEAKED**).
     - `sanitize_text('DICOM 0010,0010 = "NGUYEN^VAN^A"')` -> unchanged (**100% LEAKED**).
     - `sanitize_text("00100010: NGUYEN^VAN^A")` -> unchanged (**100% LEAKED**).
     - `sanitize_text(r"Loaded C:\Clinic\scan.dcm 0010,0010: NGUYEN^VAN^A")` -> `'Loaded <REDACTED_PATH> 0010,0010: NGUYEN^VAN^A'` (**LEAKS `NGUYEN^VAN^A`**).
  2. **Bracketed quoted lists, Python dict `repr()`, multi-JSON lines, and type-annotated tracebacks (`L307, L318, L781-795`):**
     - `sanitize_text('PatientName: ["NGUYEN", "VAN A"]')` -> unchanged (**100% LEAKED**; `bq` excludes `"`/`'` and `uq` excludes `[`).
     - `sanitize_text("OtherPatientNames: ['NGUYEN VAN A', 'TRAN THI B']")` -> unchanged (**100% LEAKED**).
     - `sanitize_text("{'patient_info': {'first': 'NGUYEN', 'last': 'VAN A'}}")` -> unchanged (**100% LEAKED**).
     - `sanitize_text('INFO {"patient_info": {"first": "NGUYEN"}} {"status": "ok"}')` -> unchanged (**100% LEAKED**; `find("{")..rfind("}")` spans both objects).
     - `sanitize_text('patient_name: str = "NGUYEN VAN A"')` -> `'patient_name: <REDACTED_PHI> "NGUYEN VAN A"'` (**LEAKS `NGUYEN VAN A`**).
  3. **Unicode whitespace, punctuation, zero-width chars, and homoglyphs (`L269, L299-319, L448-456, L800, L855`):**
     - `sanitize_text("PatientName:\u00a0NGUYEN\u00a0VAN\u00a0A")` -> unchanged (**100% LEAKED**).
     - `sanitize_text("Patient\u2019s Name: NGUYEN VAN A")` -> unchanged (**100% LEAKED**).
     - `sanitize_text("Phone 090\u2013123\u20134567")` -> unchanged (**100% LEAKED**).
     - `sanitize_text("PatientName：NGUYEN VAN A")` -> unchanged (**100% LEAKED**).
     - `sanitize_text("P\u0430tientName: NGUYEN VAN A")` / `sanitize_text("Patient\u200bName: NGUYEN VAN A")` / `sanitize_text("Call 090\u200b123\u200b4567")` -> unchanged (**100% LEAKED**).
- **Required Fix:** Extend `_DICOM_PATIENT_TAG_RE` to cover `\b0010\s*[,|]\s*[0-9a-f]{4}\b` and `\b0010[0-9a-f]{4}\b` before `[:=]`/VR; allow quoted items inside `bq` (`\[[^\[\]\r\n]*\]`) and balanced single-line `{...}` after PHI keys; scan multiple JSON objects per line via `json.JSONDecoder().raw_decode`; handle optional Python type annotation (`:\s*[A-Za-z0-9_.\[\]| ,]+\s*=`) in `_PHI_KV_RE`; normalize NBSP/curly quotes/Unicode dashes/fullwidth ASCII/zero-width format chars and Cyrillic/Greek homoglyphs (matching `ivn/phi_f06_guard.py`) before PHI matching.

### `P1-3` — `scripts/collect_logs.py:465-494, 894-907` (Multi-Level PHI Container Leak, Extended PHI Filenames & Windows-Illegal Characters Injected into Zip Member Paths)
- **Root cause:**
  1. `_sanitize_rel_path_for_bundle` (`L898-906`) uses a one-shot boolean `redact_next_under_phi_container` that resets to `False` after hashing only the immediate child directory, leaving deeper descendant segments (e.g., `patient/2026/NGUYEN_VAN_A/app.log` or git branch `patient/2026/NGUYEN_VAN_A`) completely unredacted.
  2. When a segment does not match `_is_phi_filename`, `L905` calls `_sanitize_text_core(seg)`, which can inject `<REDACTED_PHI>` (containing Windows-illegal `<`, `>`, plus surviving `:`) straight into zip member paths (`extra/logs/Address:<REDACTED_PHI>/app.log`), breaking Windows zip extraction.
  3. `_PHI_FILENAME_WORDS_PAT` (`L465-470`) omits clinical filename markers already covered in text/JSON (`fullname`, `address`, `phone`, `email`, `diachi`, `dienthoai`, `0010_0010`).
- **Exact Repro (confirmed via `build_bundle`):**
  - `logs/patient/2026/NGUYEN_VAN_A/app.log` -> bundled as **`extra/logs/patient/redacted_158a323a/NGUYEN_VAN_A/app.log`** (**LEAKS `NGUYEN_VAN_A`** in zip namelist, `manifest.json`, and stdout).
  - `logs/Address:NGUYEN/app.log` -> bundled as **`extra/logs/Address:<REDACTED_PHI>/app.log`** (contains Windows-illegal `:`, `<`, `>`).
  - `logs/FullName_NGUYEN_VAN_A.log`, `logs/Address_123_Le_Loi.log`, `logs/Phone_NGUYEN.log`, `logs/0010_0010_NGUYEN.log` -> bundled verbatim (`_is_phi_filename` returns `False`).
- **Required Fix:** Keep `in_phi_container` latched `True` for all descendants under any `_PHI_PATH_CONTAINER_SEGMENTS` directory (hashing every descendant segment, preserving only a single safe leaf extension); replace any segment modified by `_sanitize_text_core` (or containing Windows-illegal characters `<>:"|?*`) with a hashed safe segment `_hash_phi_segment(...)`; expand `_PHI_FILENAME_WORDS_PAT` to cover `fullname`/`address`/`phone`/`email`/`diachi`/`dienthoai`/`0010[._-]?[0-9a-f]{4}`.

## Non-Blocking Findings (`P2`: 3, `P3`: 4)
- **`P2-1` (`scripts/ivn_setup_clinic.py:57-64`):** While all R2 `P2-1` repros (`SetupError` unquoted apostrophe, `file://`, `/System/Volumes/Data/Users/...`, NFD Vietnamese, `OSError.filename2`) PASS, `_QUOTED_PATH_TOKEN_RE` (`L63`) requires `[\\/]` after possessive apostrophe+space and does not handle `\'`, so single-quoted directory leaves (`ValueError("Invalid 'C:\\Users\\Doctors' Clinic': bad")` -> `"Invalid '<redacted_path>' Clinic': bad"`) and escaped single-quoted paths (`ValueError(r"Invalid 'C:\Users\Dr O\'Connor\NGUYEN_VAN_A\cat.json': bad")` -> `"Invalid '<redacted_path>'Connor\\NGUYEN_VAN_A\\cat.json': bad"`) still truncate.
- **`P2-2` (`scripts/check_l6_data_readiness.py:382, 724, 920-928, 984`):** Top-level CLI input checks (`evaluate_group_b_sinus`, `evaluate_group_c_bite_scanbody`, `_resolve_margin_points_path`, `evaluate_group_d_prep_tooth`) only check `_is_reparse_or_symlink` on the leaf and immediate parent, allowing grandparent symlink ancestors (e.g., `sym_dir/sub/tooth.stl` + `sym_dir/sub/margin_points.json` where `sym_dir -> real_dir`) unlike `collect_logs._has_symlink_in_chain`. All R1 `P1-1` & R2 `P2-3` vectors remain CLOSED.
- **`P2-3` (`scripts/collect_logs.py:258-325`):** Secondary clinical/path markers not yet scrubbed in plain text: DICOM PS3.15 clinician/facility keys (`ReferringPhysicianName:`, `InstitutionName:`), `(0010,0020) LO #12345` (`#` stops `d_vruq`), multi-line YAML (`PatientName:\n  NGUYEN VAN A`), case-mismatched HTML/XML tags (`<PatientName>NGUYEN VAN A</patientname>`), single-quoted unescaped internal apostrophe (`PatientName: 'O'CONNOR'`), and tilde/env-var paths (`~/My Clinic/NGUYEN_VAN_A/scan.dcm`, `%USERPROFILE%\My Clinic\NGUYEN_VAN_A\scan.dcm`).
- **`P3-1` (`scripts/run_release_gate.py:24, 26, 62-63`):** Carried from R1/R2 — stdout denylist regex `\bopen=([1-9]\d*)\b` instead of positive `open=0` / `--require-exhausted`.
- **`P3-2` (`scripts/setup_windows.ps1:115-130`):** Carried from R1/R2 — silently skips pytest if `$SmokeTargets.Count == 0`.
- **`P3-3` (`scripts/Launch_ImplantVN.bat:151, 186, 222-226`):** Carried from R2 — `:trim_trailing_backslash` trims bare `\` to empty string; minor parser strictness diff vs `launcher.py:62`.
- **`P3-4` (`scripts/windows_smoke_bundle.py:159`, `scripts/clinic_preflight.py:343`, `scripts/collect_logs.py:1167-1177` & `scripts/workstation_check.py:178`):** Carried from R2 — `float(10**400)` `OverflowError`, negative `disk_free_gib` permitted in `_sanitize_preflight_payload`, and `collect_logs.py:1176` only checks `tempdir/workstation_report.json` when `Path.home()` raises `RuntimeError`, not when `workstation_check.py:178` fell back to `tempdir` due to `OSError` under a valid home dir.

## Checklist Disposition (`V2-165 R3`)
| Item | Target | Status | Notes |
|---|---|---|---|
| `P0-01` | `check_windows_readiness.py`, `check_portability.py`, `run_release_gate.py`, `setup_windows.ps1`, `windows_smoke_bundle.py` | **PASS** | `--strict` exits `1`, `0` violations/findings, quick gate `ok: true` (`P3-1`, `P3-2` non-blocking). |
| `P0-02` (Symlinks / `out_dir`) | `scripts/collect_logs.py` | **PASS** | R1 `P0-1` & R2 `P2-2` **CLOSED** (`0` exfiltration, `0` write-through on symlinked `out_dir` or `zip_path`). |
| `P0-02` (PHI / Paths / Encoding / Perf) | `scripts/collect_logs.py` | **FAIL** | R2 repros closed, but blocked by **`P0-1`** (macOS APFS firmlink & single-quoted/special path leaks), **`P0-2`** (R3 quadratic $O(N^2)$ `_XML_ELEMENT_RE` hang + unbounded read), **`P1-1`** (non-NUL binary & invalid UTF-8/CP1252 PHI bypass), **`P1-2`** (unparenthesized `0010,0010`, lists, multi-JSON/Python dict, Unicode/homoglyphs), and **`P1-3`** (multi-level `patient/` leak & Windows-illegal zip member chars). |
| `P0-03` | `scripts/check_l6_data_readiness.py` | **PASS** | R1 `P1-1`, R2 `P2-3` **CLOSED** (`margin_points.json` strict JSON verified on `.venv` & PythonSlicer `3.9.10`; `P2-2` non-blocking). |
| `P0-06` & `P2-04` | `scripts/windows_smoke_bundle.py` | **PASS** | Fail-closed pytest & strict `sys.flags.utf8_mode` preserved (`P3-4` non-blocking). |
| `P1-02..P1-06`, `P2-01`, `P3-02` | 5 CLI scripts, `workstation_check.py`, `ivn_setup_clinic.py`, `launcher.py`, `Launch_ImplantVN.bat`, `clinic_preflight.py` | **PASS** | R2 `P2-1` **CLOSED** (`208/208` regression tests + `real_lower`/`real_upper` `ready` on PythonSlicer `3.9.10`; `P2-1`, `P3-3`, `P3-4` non-blocking). |
