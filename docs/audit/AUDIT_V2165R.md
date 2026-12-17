VERDICT: FAIL
Audited Commit SHA: `6d0be9f0` (`team/AUDIT-V2165` / `V2-165 R2`) · Main Base SHA: `9bbd2f86` · Auditor: `Neon Extra` (`gultra2`, independent opposite model)
Finding Counts: `P0: 2 | P1: 2 | P2: 3 | P3: 5`

## Executive Verdict
- **FAIL — Blocking `P0` (2) and `P1` (2) findings remain in `scripts/collect_logs.py` ONLY.**
- **7 of 8 Round-1 findings from `docs/audit/AUDIT_V2165.md` are genuinely CLOSED:**
  - `P0-1` (`collect_logs.py` symlink/traversal exfiltration): **CLOSED** (all nested, external, chained, relative, broken, aliased symlinks & `..` traversals rejected fail-closed; `0` exfiltrated bytes).
  - `P1-1` & `P2-3` (`check_l6_data_readiness.py` auto-discovered manifest/meta/margin symlinks, `"."`, NTFS ADS `:`, strict `sys.flags.utf8_mode`): **CLOSED** (`22/22` unsafe path vectors rejected).
  - `P1-2` (`ivn_setup_clinic.py` space/UNC/`/Volumes` path redaction): **CLOSED** (all Round-1 repros + `OSError` apostrophe paths redacted; minor non-blocking `P2-1` residual on unquoted apostrophe inside `ValueError`/`SetupError`).
  - `P2-1` (`workstation_check.py` empty/relative `LOCALAPPDATA` fallback + `collect_logs.py` discovery + docstring): **CLOSED**.
  - `P2-2` & R1 `P3-3` (non-finite floats in `collect_logs.py`/`windows_smoke_bundle.py`/`clinic_preflight.py`, negative/zero/non-finite `--min-free-gib`, unrounded `4.96 GiB` disk check): **CLOSED**.
  - `P2-4` & R1 `P3-2` (`Launch_ImplantVN.bat` strict numeric/dot/preview-date parser parity, CRLF/ASCII/no-BOM, directory guard, trailing backslash trim): **CLOSED**.
- **Why R2 FAILS (`P0-2` partial closure + R2 regression in `scripts/collect_logs.py`):**
  1. **`P0-1` (R2 Regression):** To handle space-containing paths, `_PATH_CONT_PAT` was made space-greedy up to `:\s` and runs **before** `_DICOM_PATIENT_TAG_RE` and `_PHI_KV_RE`. On any standard single-line log containing an unquoted path before a `Key: Value` PHI pair (e.g., `INFO C:\Users\clinic\loader.py Loaded PatientName: NGUYEN VAN A` or `Error reading C:\Clinic\scan.dcm for Bệnh nhân: Nguyễn Văn A`), the path regex **swallows the PHI key** before `: ` and leaks the patient name/DOB/DICOM tag verbatim! Paths with apostrophes (`Dr O'Connor`) and `file://` UNC/host URLs also leak.
  2. **`P0-2` (Windows Encoding Bypass):** `collect_logs.py` reads all log/JSON files as plain `utf-8` (`errors="replace"`). Windows PowerShell 5.1 defaults — **UTF-8 BOM `.json`** (`Set-Content -Encoding UTF8`) and **UTF-16LE `.log`/`.txt`** (`>` / `Out-File`) — completely bypass `sanitize_json_value` and `sanitize_text`, leaking nested PHI JSON and raw UTF-16 PHI verbatim into the zip.
  3. **`P1-1` (Dot-Separated & Suffix PHI Filename Leaks):** `_safe_skipped_display` appends `''.join(p.suffixes)` (`PATIENT.NGUYEN_VAN_A.dcm` -> `'<REDACTED_FILE>.NGUYEN_VAN_A.dcm'`), `_sanitize_rel_path_for_bundle` appends unchecked `.suffix` (`PATIENT.NGUYEN_VAN_A` -> `'redacted_a013c1fe.nguyen_van_a'` in `git_commit.txt`), and `_PHI_BASENAME_RE` misses suffix/BN/camel filenames (`NGUYEN_VAN_A_patient.log`, `BN_NGUYEN_VAN_A.log`, `patientNGUYEN.log`).
  4. **`P1-2` (Clinical Text PHI Gaps):** Escaped quotes in JSON log lines (`\"`), comma/apostrophe names (`NGUYEN, VAN A`, `O'CONNOR`), common VN phone formats (`090-1234567`, `84-901-234-567`, `+84 (0)90 123 4567`), `Address:`, `OtherPatientNames:`, `(0010,0010) = ...`, XML `<PatientName>...</PatientName>`, and `home_address`/`mobile_phone` JSON keys pass unredacted.
- **Codebase state:** Strictly read-only audit; `0` edits to `ivn/`, `slicer/`, `tests/`, `scripts/`, or `outputs/`. Only `docs/audit/AUDIT_V2165R.md` created; `0` temp files left behind.

## Verification & Sandbox Coverage Summary
- **Static & AST Gates (PASS):**
  - `python3 scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.` (exit `0`).
  - `python3 scripts/check_windows_readiness.py --strict ivn slicer scripts` -> `Windows readiness: 274 files, 0 findings (strict)` (exit `0`).
  - `python3 scripts/run_release_gate.py --quick --json` -> `{"ok": true, "steps": [{"step": "check_portability.py", "status": "passed"}, {"step": "check_windows_readiness.py", "status": "passed"}, {"step": "check_wp_gate.py", "status": "passed"}]}` (exit `0`).
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) + `compile()` + `from __future__ import annotations`: **11/11 PASS** across all 10 modified production `.py` files + `tests/test_v2_165_windows_packaging_release_gate_and_security_p0_hotfix.py`.
  - `allow_nan=False` AST check on all `json.dump`/`json.dumps` calls: **8/8 scripts PASS** (`0` missing calls).
  - Binary encoding check on `scripts/setup_windows.ps1` (153 CRLF), `scripts/Launch_ImplantVN.bat` (315 CRLF), `scripts/Launch_DIBIX_Studio.bat` (119 CRLF): **PASS** (`bom=False`, `bare_lf=0`, `bare_cr=0`, `non_ascii=0`).
- **Pytest & Standalone Adversarial Probes (`Python 3.14` in sandbox):**
  - `PYTHONPATH=.:slicer/ImplantVN python3 -m pytest -q tests/test_v2_165_windows_packaging_release_gate_and_security_p0_hotfix.py -k "not test_p0_02_collect_logs_scrubs_phi_blocks_symlinks_and_redacts_stdout_and_git_untracked"` -> **33 passed, 1 deselected** (git-init test skipped per sandbox constraint).
  - `tests/test_portability.py` + `tests/test_v2_18_scripts_regression.py` + `tests/test_v2_26_launcher.py` (excluding `pydicom`-dependent test) -> **78 passed, 1 deselected**.
  - Adversarial Probes A, B, C, D, E, F executed directly via stdin `python3` (zero temp files created).

## Round-1 Finding Closure Matrix (`docs/audit/AUDIT_V2165.md`)
| R1 ID | Target | R2 Status | Verification Summary |
|---|---|---|---|
| `P0-1` | `scripts/collect_logs.py` symlinks/traversal | **CLOSED** | Lexical root-to-leaf `_has_symlink_in_chain` + `_has_dotdot` + `_lexically_starts_inside` blocked all nested, external, chained, relative, broken, aliased symlinks & `..` traversals (Probes A1–A5: `leaked=[]`). Residual write-through on symlinked default `out_dir` logged as `P2-2`. |
| `P0-2` | `scripts/collect_logs.py` PHI scrubbing & filenames | **OPEN / REGRESSED** | Simple JSON/VN/UNC/quoted-git-rename vectors now pass, **but** R2 introduced greedy path-eats-PHI-key regression (`P0-1`) and left Windows UTF-8-BOM/UTF-16LE (`P0-2`), dot-separated/suffix PHI filename (`P1-1`), and clinical text/phone/quote (`P1-2`) leaks. |
| `P1-1` | `scripts/check_l6_data_readiness.py` auto-discovered symlinks | **CLOSED** | `sinus_case.json`, `meta.json`, `<stem>_margin.json`, `margin_points.json`, `<stem>_margin.npz`, explicit margins & meshes all validated via `_safe_child_path` / `_is_reparse_or_symlink` (Probe C2). |
| `P1-2` | `scripts/ivn_setup_clinic.py` space/UNC/Volumes paths | **CLOSED** | All 4 R1 repros + `OSError` apostrophes redacted (`L87-98`). Minor `ValueError`/`SetupError` unquoted apostrophe residual logged as `P2-1`. |
| `P2-1` | `scripts/workstation_check.py` & `scripts/collect_logs.py` | **CLOSED** | Empty/whitespace/relative `LOCALAPPDATA` falls back to `Path.home()`; `collect_logs.py` auto-discovers new path; docstring updated. |
| `P2-2` | Non-finite floats & `--min-free-gib` | **CLOSED** | `collect_logs.py`, `windows_smoke_bundle.py`, and `clinic_preflight.py` sanitize/reject `NaN`/`Inf`/`-Inf`/`<=0` and `4.96 GiB` (also closes R1 `P3-3`). |
| `P2-3` | `scripts/check_l6_data_readiness.py` `"."`, ADS `:`, `utf8_mode` | **CLOSED** | `22/22` unsafe `_safe_child_path` inputs rejected; `utf8_mode` strictly reads `sys.flags.utf8_mode` (Probe C1). |
| `P2-4` | `scripts/Launch_ImplantVN.bat` version parser & CRLF | **CLOSED** | Strict numeric/dot/leading-zero/preview-date parity verified across 26 edge cases; `if not exist "%EXE%\*"` + `:trim_trailing_backslash` close R1 `P3-2`; 315 CRLF, pure ASCII, no BOM. |

## Blocking Findings (`P0`: 2, `P1`: 2)

### `P0-1` — `scripts/collect_logs.py:85-109, 373-384` (R2 Regression: Greedy Path Scrubbing Swallows PHI Keys Before `: `, Exposing Patient Names/DOB/DICOM Tags Verbatim; Apostrophe Path Truncation & `file://` UNC Bypass)
- **Root cause:**
  1. `_PATH_CONT_PAT = r"(?:(?!:\s)[^\r\n\"'<>|;\]}])*"` (`L85`) consumes arbitrary spaces and words up to `:\s` or `'`, and ALL five path passes (`home_re` `L373`, `_HOME_PATH_RE` `L379`, `_UNC_PATH_RE` `L380`, `_WIN_ABS_PATH_RE` `L381`, `_POSIX_PATIENT_PATH_RE` `L382`) run **before** `_DICOM_PATIENT_TAG_RE` (`L383`) and `_PHI_KV_RE` (`L384`). Whenever an unquoted path appears on the same log line before a `Key: Value` PHI marker, the path regex destroys the PHI key (`PatientName`, `Bệnh nhân`, `Họ và tên`, `dob`, `(0010,0010) Patient`), stopping right before `: ` or `'` and leaving the PHI value completely bare.
  2. Excluding `'` from `_PATH_CONT_PAT` (`L85, 94, 98-99, 102, 107`) truncates apostrophe-containing paths (`Dr O'Connor`) even inside double-quoted JSON strings, leaking the patient directory tail.
  3. `file://` host/UNC URLs fail all lookbehinds (`(?<![A-Za-z0-9_:])//` and `(?<![...:/])/`) and pass through 100% unredacted.
- **Exact Repro (all confirmed `LEAK` in Probes B1, B2, B3, E2, E3):**
  - `collect_logs.sanitize_text(r"2026-12-16 19:00:00 INFO C:\Users\clinic\ImplantVN\loader.py Loaded PatientName: NGUYEN VAN A")` -> `'2026-12-16 19:00:00 INFO <USER_HOME>: NGUYEN VAN A'` (**LEAKS `NGUYEN VAN A`**)
  - `collect_logs.sanitize_text("[VTK] Loaded /Users/clinic/cases/cbct.nii.gz for PatientName: NGUYEN VAN A")` -> `'[VTK] Loaded <USER_HOME>: NGUYEN VAN A'` (**LEAKS `NGUYEN VAN A`**)
  - `collect_logs.sanitize_text(r"Error reading C:\Clinic\scan.dcm for Bệnh nhân: Nguyễn Văn A")` -> `'Error reading <REDACTED_PATH>: Nguyễn Văn A'` (**LEAKS `Nguyễn Văn A`**)
  - `collect_logs.sanitize_text("Failed on /Volumes/USB/scan.dcm (Họ và tên: Trần Thị B)")` -> `'Failed on <REDACTED_PATH>: Trần Thị B)'` (**LEAKS `Trần Thị B`**)
  - `collect_logs.sanitize_text("Processing /private/var/tmp/case.json - dob: 1985-04-12")` -> `'Processing <REDACTED_PATH>: 1985-04-12'` (**LEAKS `1985-04-12`**)
  - `collect_logs.sanitize_text("In /Users/alice/x.py (0010,0010) Patient's Name: NGUYEN^VAN^A")` -> `"In <USER_HOME>'s Name: NGUYEN^VAN^A"` (**LEAKS `NGUYEN^VAN^A`**)
  - `collect_logs.sanitize_text(r"C:\Users\Dr O'Connor\Desktop\NGUYEN_VAN_A\scan.txt")` -> `"<USER_HOME>'Connor\\Desktop\\NGUYEN_VAN_A\\scan.txt"` (**LEAKS `Connor\Desktop\NGUYEN_VAN_A\scan.txt`**)
  - `collect_logs.sanitize_text('{"path": "/Users/Dr O\'Connor/Clinic Data/NGUYEN_VAN_A/scan.log"}')` -> `'{"path": "<USER_HOME>\'Connor/Clinic Data/NGUYEN_VAN_A/scan.log"}'` (**LEAKS**)
  - `collect_logs.sanitize_text("file://ClinicServer/Patients/NGUYEN_VAN_A/cbct.dcm")` -> unchanged (**100% LEAKED**); `file://localhost/Users/alice/NGUYEN_VAN_A/scan.log` -> unchanged (**100% LEAKED**); `file:///Users/alice/NGUYEN_VAN_A/cbct.dcm` -> `'fil<USER_HOME>'` (accidental match on `e:///Users`).
- **Required Fix:** Run `_DICOM_PATIENT_TAG_RE` and `_PHI_KV_RE` **before** unquoted path scrubbing (so PHI keys are never eaten prior to value redaction), scrub double-quoted paths `"..."` (allowing internal `'`) and `file://` URIs explicitly before unquoted paths, and allow internal apostrophes (`(?:'(?=[A-Za-z0-9]))` or non-quote-delimited apostrophes) in unquoted paths.

### `P0-2` — `scripts/collect_logs.py:663-670, 705, 738, 826-830` (Windows UTF-8 BOM JSON & PowerShell UTF-16LE Logs Completely Bypass PHI Scrubbing)
- **Root cause:**
  1. `_load_workstation_report` (`L705`), `_load_optional_log` (`L738`), and `_collect_extra_files` (`L826`) read files with `encoding="utf-8", errors="replace"`.
  2. On Windows PowerShell 5.1, `Set-Content -Encoding UTF8` emits a UTF-8 BOM (`\xef\xbb\xbf`). `json.loads(raw)` at `L665` raises `JSONDecodeError("Unexpected UTF-8 BOM")`, silently falling back to `sanitize_text(raw)` and bypassing `sanitize_json_value` / `_redact_phi_json_subtree` completely.
  3. On Windows PowerShell 5.1, `>` / `Out-File` writes **UTF-16LE with BOM (`\xff\xfe`)**. Decoding UTF-16LE bytes as UTF-8 (`errors="replace"`) yields NUL-interleaved ASCII (`P\x00a\x00t\x00i\x00e\x00n\x00t\x00...`), defeating **100%** of `sanitize_text` regexes and writing raw UTF-16 PHI straight into the zip archive.
- **Exact Repro (confirmed `LEAK` in Probes B7b, E1, E5):**
  - `bom_json = '\ufeff{"patient_info": {"first": "NGUYEN", "last": "VAN A"}, "address": "123 Le Loi, Q1"}'`
    - `collect_logs._format_json_or_text_bytes(bom_json).decode("utf-8")` -> `'\ufeff{"patient_info": <REDACTED_PHI>"first": "NGUYEN", "last": "VAN A"}, "address": "123 Le Loi, Q1"}'` (**LEAKS `NGUYEN`, `VAN A`, `123 Le Loi, Q1`**; without BOM all three are `<REDACTED_PHI>`).
  - `(repo / "logs" / "utf16le_notes.log").write_bytes("PatientName: NGUYEN VAN A\nPhone: 0901234567\n".encode("utf-16"))`
    - `build_bundle(...)` writes `b'\xef\xbf\xbd\xef\xbf\xbdP\x00a\x00t\x00i\x00e\x00n\x00t\x00N\x00a\x00m\x00e\x00:\x00 \x00N\x00G\x00U\x00Y\x00E\x00N\x00 \x00V\x00A\x00N\x00 \x00A\x00\n\x00P\x00h\x00o\x00n\x00e\x00:\x00 \x000\x009\x000\x001\x002\x003\x004\x005\x006\x007\x00\n\x00'` verbatim into `extra/logs/utf16le_notes.log` (**0% redacted**).
- **Required Fix:** Read raw bytes via a BOM-aware decoder helper (`\xff\xfe`/`\xfe\xff` -> `utf-16`, `\xff\xfe\x00\x00`/`\x00\x00\xfe\xff` -> `utf-32`, `\xef\xbb\xbf` -> `utf-8-sig`, otherwise `utf-8` with `errors="replace"`), strip leading `\ufeff` in `_format_json_or_text_bytes`, and reject files containing embedded NUL bytes after decoding (fail-closed binary/BOM-less UTF-16 guard).

### `P1-1` — `scripts/collect_logs.py:155-162, 392-434` (Dot-Separated & Suffix-Position PHI Filenames Leak Patient Names in Skipped Output, `git_commit.txt`, Zip Namelist & `manifest.json`)
- **Root cause:**
  1. `_safe_skipped_display` (`L432`) returns `f"<REDACTED_FILE>{''.join(p.suffixes)}"` and `_sanitize_rel_path_for_bundle` (`L420`) appends `PurePosixPath(seg).suffix.lower()` without verifying that each suffix is in `_KNOWN_STRIP_EXTS`. Any dot-separated patient filename (`PATIENT.NGUYEN_VAN_A.dcm`, `PATIENT.NGUYEN_VAN_A`) has `.NGUYEN_VAN_A` treated as a file extension and appended verbatim to the redacted output.
  2. `_PHI_BASENAME_RE` (`L155-162`) requires a trailing separator/digit after the PHI marker, missing suffix-position (`NGUYEN_VAN_A_patient.log`), `BN_` (`BN_NGUYEN_VAN_A.log`), and lowercase-camel (`patientNGUYEN.log`) PHI filenames.
- **Exact Repro (confirmed `LEAK` in Probes B7, B7b, E5, F):**
  - `collect_logs._safe_skipped_display("/repo/logs/PATIENT.NGUYEN_VAN_A.dcm")` -> **`'<REDACTED_FILE>.NGUYEN_VAN_A.dcm'`** (printed to stdout & recorded in `res["skipped"]`).
  - `collect_logs._sanitize_rel_path_for_bundle("PATIENT.NGUYEN_VAN_A")` -> **`'redacted_a013c1fe.nguyen_van_a'`** (written to `git_commit.txt` for `A  PATIENT.NGUYEN_VAN_A`).
  - `repo/logs/NGUYEN_VAN_A_patient.log` -> `_is_phi_filename` returns `False`; bundled verbatim as `extra/logs/NGUYEN_VAN_A_patient.log` in zip namelist, `manifest.json`, and stdout (`A  NGUYEN_VAN_A_patient.txt` verbatim in `git_commit.txt`).
- **Required Fix:** Preserve only trailing extensions present in `_KNOWN_STRIP_EXTS` (checking suffixes right-to-left and stopping at the first unknown token) in both `_safe_skipped_display` and `_sanitize_rel_path_for_bundle`, and match PHI keywords regardless of prefix/suffix position (including `bn` and case-insensitive camel boundaries).

### `P1-2` — `scripts/collect_logs.py:113-153, 436-440` (Clinical Text & JSON PHI Scrubbing Gaps: Escaped Quotes, Comma/Apostrophe Names, Common VN Phones, `Address:`, DICOM `=`, XML Tags)
- **Root cause & Exact Repro (all confirmed `LEAK` in Probes B5, B6, B8):**
  - **JSON escaped quotes (`L132` `(?P<dq>[^\"\r\n]*)`):** `sanitize_text(r'{"PatientName": "NGUYEN \"DOC\" VAN A"}')` -> `'{"PatientName": "<REDACTED_PHI>"DOC\\" VAN A"}'` (leaks `DOC\" VAN A"` and breaks JSON; use `(?:\\.|[^\"\\\r\n])*`).
  - **Comma / apostrophe in unquoted names (`L132` excludes `,` and `'` from `uq`):**
    - `sanitize_text("PatientName: NGUYEN, VAN A")` -> `'PatientName: <REDACTED_PHI>, VAN A'` (leaks `VAN A`).
    - `sanitize_text("PatientName: O'CONNOR")` -> `"PatientName: <REDACTED_PHI>'CONNOR"` (leaks `'CONNOR`).
  - **Common VN phone & ID formats (`L143-153`):** `090-1234567`, `84-901-234-567`, `+84 (0)90 123 4567`, `BN 999123`, `HSBA 2026-9912` -> **100% unredacted**.
  - **Clinical KV / DICOM / XML / JSON keys (`L113-142`):**
    - `Address: 123 Nguyen Hue, Q1, HCMC`, `OtherPatientNames: NGUYEN VAN A`, `(0010,0010) = NGUYEN^VAN^A`, `<PatientName>NGUYEN VAN A</PatientName>` -> **100% unredacted**.
    - `sanitize_json_value({"home_address": "123 Le Loi", "mobile_phone": "090-1234567"})` -> **100% unredacted** (meanwhile `(?i)` on `_PHI_JSON_KEY_TOKEN_RE` `L136` causes `{"adobe_version": "1.2.3"}` to falsely redact as `"<REDACTED_PHI>"`).

## Non-Blocking Findings (`P2`: 3, `P3`: 5)
- **`P2-1` (`scripts/ivn_setup_clinic.py:55-57`):** `_PATH_TOKEN_RE` excludes `'` (`[^\r\n\"'<>|;\]}]`), so non-`OSError` exceptions carrying an unquoted path with an apostrophe — including production `ivn/real_setup.py:451` (`raise SetupError(f"Đích là thư mục {target}")`) — truncate at `'` and leak the tail to stderr (Probe D1: `SetupError(r"Đích là thư mục C:\Users\Dr O'Connor\Clinic Data\NGUYEN_VAN_A")` -> `"Đích là thư mục <redacted_path>'Connor\\Clinic Data\\NGUYEN_VAN_A"`). Note: `file:///` also slightly trims `file` to `fil<redacted_path>`.
- **`P2-2` (`scripts/collect_logs.py:962-968, 1039`):** Default `out_dir = repo_root / "logs"` is never checked with `_has_symlink_in_chain` / `_is_reparse_or_symlink` before `out_dir.mkdir()` and `zip_path.write_bytes()`. If `repo/logs` is a symlink to `outside_dir`, `collect_logs.py` refuses to read from it yet writes the zip archive through it into `outside_dir` (Probe A6).
- **`P2-3` (`scripts/check_l6_data_readiness.py:950-951`):** `_load_margin_points_and_params` still calls plain `json.loads(raw_text)` instead of `_read_strict_json(path)`, silently accepting duplicate JSON keys and `NaN`/`Infinity` values in `margin_points.json` (Probe C4).
- **`P3-1` (`scripts/run_release_gate.py:24, 26, 62-63`):** Carried from R1 — uses stdout denylist regex `\bopen=([1-9]\d*)\b` instead of positive `open=0` / `--require-exhausted` (empty stdout with exit `0` passes).
- **`P3-2` (`scripts/setup_windows.ps1:115-130`):** Carried from R1 — skips pytest silently if `$SmokeTargets.Count == 0`.
- **`P3-3` (`scripts/Launch_ImplantVN.bat:151, 186, 222-226`):** `:trim_trailing_backslash` trims bare `\` or `\\` (`--bundle-dir \`) to empty string, silently dropping `--bundle-dir` instead of exiting `2`; minor parser strictness difference vs `launcher.py:62` (`.bat` rejects `Slicer 5.8.1-2025-` and `Slicer 5.8.1.2.3`, stricter than `launcher.py`).
- **`P3-4` (`scripts/windows_smoke_bundle.py:159` & `scripts/clinic_preflight.py:343`):** `float(val)` raises `OverflowError` on huge ints (`10**400`; unreachable from real `shutil.disk_usage`), and `windows_smoke_bundle._sanitize_preflight_payload` permits negative `disk_free_gib` (`-1.0`).
- **`P3-5` (`scripts/collect_logs.py:296-302, 582` & `scripts/workstation_check.py:178`):** `is_forbidden_path` does not strip spaces on intermediate suffixes (`scan.dcm .txt` allowed in Probe A12); `collect_git_info` leaves PHI branch names (`patient/NGUYEN_VAN_A`) unredacted (Probe F); `workstation_check.py:178` OSError fallback writes `tempdir/workstation_report.json` while `collect_logs.py:659` checks `tempdir/DIBIX_Studio_logs/workstation_report.json`.

## Checklist Disposition (`V2-165 R2`)
| Item | Target | Status | Notes |
|---|---|---|---|
| `P0-01` | `check_windows_readiness.py`, `check_portability.py`, `run_release_gate.py`, `setup_windows.ps1`, `windows_smoke_bundle.py` | **PASS** | `--strict` exits `1`, `DEFAULT_TARGETS=("ivn","slicer","scripts")`, quick gate `ok: true` (`P3-1`, `P3-2` non-blocking). |
| `P0-02` (Symlinks) | `scripts/collect_logs.py` | **PASS** | R1 `P0-1` **CLOSED** (`0` exfiltration across all symlink/traversal chains; `P2-2` non-blocking write-through on symlinked `out_dir`). |
| `P0-02` (PHI) | `scripts/collect_logs.py` | **FAIL** | Blocked by **`P0-1`** (greedy path-eats-PHI-key regression + apostrophe/`file://`), **`P0-2`** (Windows UTF-8 BOM JSON & UTF-16LE log bypass), **`P1-1`** (dot-separated/suffix PHI filename leaks), and **`P1-2`** (escaped quotes/comma-apostrophe names/VN phones/Address/DICOM `=`/XML). |
| `P0-03` | `scripts/check_l6_data_readiness.py` | **PASS** | R1 `P1-1` & `P2-3` **CLOSED** (`22/22` unsafe paths + all auto-discovered symlinks rejected; strict `sys.flags.utf8_mode`; `P2-3` non-blocking). |
| `P0-06` & `P2-04` | `scripts/windows_smoke_bundle.py` | **PASS** | Missing/empty/`passed==0`/`skipped>0` fail closed; strict `utf8_mode`; R1 `P2-2` `NaN`/`Inf` fixed (`P3-4` non-blocking). |
| `P1-02..P1-06`, `P2-01`, `P3-02` | 5 CLI scripts, `workstation_check.py`, `ivn_setup_clinic.py`, `launcher.py`, `Launch_ImplantVN.bat`, `clinic_preflight.py` | **PASS** | R1 `P1-2`, `P2-1`, `P2-2`, `P2-4`, `P3-2`, `P3-3` **CLOSED** (`P2-1`, `P3-3`, `P3-4`, `P3-5` non-blocking). |
