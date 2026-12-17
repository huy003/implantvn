VERDICT: FAIL
Audited Commit SHA: `e2fac4e` (`team/AUDIT-V2165` / `V2-165`) · Main Base SHA: `0cb110f` · Auditor: `Neon Extra` (`gultra2`, independent opposite model to `Carbon High`)
Finding Counts: `P0: 2 | P1: 2 | P2: 4 | P3: 4`

## Executive Verdict
- **FAIL — Blocking `P0` (2) and `P1` (2) findings remain open.** While `P0-01` (release gate / strict Windows readiness / portability `slicer` default), `P0-06` & `P2-04` (`windows_smoke_bundle.py`), `P1-02` (cp1252-safe UTF-8 stream helpers), `P1-04` & `P3-02` (`launcher.py` & `Launch_ImplantVN.bat` core hardening), `P1-06` (`MIN_DISK_FREE_GIB = 5.0`), `P2-01` (`allow_nan=False` AST across all 8 scripts), and Python 3.9 AST (`11/11` files) all **PASS**, adversarial exploitation broke **`P0-02` (`scripts/collect_logs.py`)** in both symlink/traversal exfiltration (`P0-1`) and PHI scrubbing / forbidden-extension filtering (`P0-2`), and found incomplete symlink containment in **`P0-03` (`scripts/check_l6_data_readiness.py`, `P1-1`)** and space/UNC path PHI leaks in **`P1-05` (`scripts/ivn_setup_clinic.py`, `P1-2`)**.
- **Codebase state:** Strictly read-only audit; `0` edits to `ivn/`, `slicer/`, `tests/`, `scripts/`, or `outputs/`. Only `docs/audit/AUDIT_V2165.md` created.

## Verification & Sandbox Coverage Summary
- **Static & AST Gates (PASS):**
  - `python3 scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.` (exit `0`).
  - `python3 scripts/check_windows_readiness.py --strict ivn slicer scripts` -> `Windows readiness: 274 files, 0 findings (strict)` (exit `0`).
  - `python3 scripts/run_release_gate.py --quick --json` -> `{"ok": true, "steps": [{"step": "check_portability.py", "status": "passed"}, {"step": "check_windows_readiness.py", "status": "passed"}, {"step": "check_wp_gate.py", "status": "passed"}]}` (exit `0`).
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) + `compile()` + `from __future__ import annotations`: **11/11 PASS** across all 10 modified production `.py` files + `test_v2_165`.
  - `allow_nan=False` AST check on all `json.dump`/`json.dumps` calls: **8/8 scripts PASS** (`0` missing calls).
  - Binary encoding check on `scripts/setup_windows.ps1` (153 CRLF), `scripts/Launch_ImplantVN.bat` (252 CRLF), `scripts/Launch_DIBIX_Studio.bat` (119 CRLF): **PASS** (`bom=False`, `bare_lf=0`, `bare_cr=0`, pure ASCII).
- **Pytest & Standalone Adversarial Probes (`Python 3.14.6` / `NumPy 2.5.1` / `SciPy 1.18.1` / `pytest 9.2.0`):**
  - `tests/test_portability.py` + `tests/test_v2_18_scripts_regression.py`: **67 passed, 0 failed**.
  - `tests/test_v2_26_launcher.py`: **11/12 passed** (`test_offline_bundle_requires_manifest_and_cached_masks` blocked by missing `pydicom` in system Python 3.14 outside `.venv`).
  - `tests/test_v2_165_...py` & `tests/test_v2_55_...py`: collection blocked in sandbox by missing `pydicom` (`ImplantVNLib/logic/__init__.py -> layers.py -> ivn/geom/dicom_io.py:33`); `tests/test_collect_logs.py`: 1/6 passed, 5/6 blocked by sandbox `git init` exit 128 (`test_collect_logs_outside_git_and_run_pytest` passed). All V2-165 logic and adversarial vectors were exercised directly via standalone Python 3.14 probes (Probes A, B, C1-C8, D1-D4). Lead will run `.venv` + headless `PythonSlicer 3.9.10` + `real_lower`/`real_upper`.

## Blocking Findings (`P0`: 2, `P1`: 2)

### `P0-1` — `scripts/collect_logs.py:127-147, 200-216, 365, 392, 424-479` (`P0-02` Symlink & Traversal File Exfiltration Bypasses)
- **Root cause:**
  1. `_has_symlink_in_chain(path, stop_at=...)` (`L127-147`) returns `False` whenever `path` is outside `stop_at` (`L131-132, L138-139`), AND when `path` is lexically unresolved relative to a resolved `stop_at` (e.g., macOS `/tmp/...` vs `/private/tmp/...`), `L137` resolves `path.resolve()` **before** walking components — erasing the symlink before `_is_reparse_or_symlink` ever inspects it!
  2. `_load_workstation_report` (`L365`) and `_load_optional_log` (`L392`) call `_check_candidate_file(candidate, repo_root=repo_root)` with `allowed_root=None` (`stop_at=repo_root`), so any file inside a symlinked parent directory outside `repo_root` bypasses symlink checks.
  3. `_collect_extra_files` (`L476, L478`) sets `allowed_root=item` (dirs) or `allowed_root=item.parent` (files), which (a) never checks symlink ancestors above `item`/`item.parent` (e.g., `repo/logs/sym_dir/sub/note.txt`), and (b) makes containment (`path_res in root_res.parents`) tautological, permitting `..` traversal escaping `repo/logs` (`repo/logs/../../outside_dir/sub/note.txt`).
- **Exact Repro (all confirmed `LEAKED=True` in Probes A1, A2, A4-A8, D4):**
  - Given `repo/logs/sym_dir -> outside_dir` (containing `sub/note.txt` with `"EXFIL_NESTED_SUB_NOTE"`):
    - `collect_logs.build_bundle(repo_root=repo, out_dir=out, extra=[repo / "logs" / "sym_dir" / "sub" / "note.txt"])` -> **bundles `extra/note.txt` (`LEAKED=True`)**.
    - `collect_logs.build_bundle(repo_root=repo, out_dir=out, extra=[repo / "logs" / "sym_dir" / "sub"])` -> **bundles `extra/note.txt` (`LEAKED=True`)**.
  - Given `sym_outside -> outside_dir` (outside `repo` containing `ws.json`, `pytest.log`, `tb.txt`):
    - Passing `workstation_report=sym_outside / "ws.json"`, `pytest_log=sym_outside / "pytest.log"`, `traceback_path=sym_outside / "tb.txt"` -> **all 3 bundled into zip (`LEAKED=True`)**; `_has_symlink_in_chain(sym_outside / "f.txt", stop_at=repo)` returns `False`.
  - Given symlinked `alias_base -> base` and internal repo symlink `repo/sym_inner -> repo/real_inner`:
    - `collect_logs.build_bundle(repo_root=repo, out_dir=out, workstation_report=alias_base / "repo" / "sym_inner" / "ws.json")` -> **bundles `workstation_report.json` (`LEAKED=True`)** because `L137` resolved `sym_inner` away.
  - Given `trav = repo / "logs" / ".." / ".." / "outside_dir" / "sub" / "note.txt"`:
    - `collect_logs.build_bundle(repo_root=repo, out_dir=out, extra=[trav])` -> **bundles `extra/note.txt` (`LEAKED=True`)**.
- **Required Fix:** Walk the **unresolved** lexical components (never calling `.resolve()` prior to symlink inspection) for every ancestor inside `repo_root` (when the path is under `repo_root`, aligning OS-level symlinked prefixes like `/tmp -> /private/tmp` only above `repo_root`) AND for external inputs (`--extra`, `--workstation-report`, `--pytest-log`, `--traceback`), reject any `".."` component and reject any symlink/reparse point in the input path or its walked descendants (and if an `--extra` path starts inside `repo_root`, enforce `allowed_root = repo_root`).

### `P0-2` — `scripts/collect_logs.py:54-84, 227-265, 310-317, 441-501` (`P0-02` Multi-Vector PHI Scrubbing & Forbidden-Extension Bypasses)
- **Root cause & Exact Repro (all confirmed `LEAKED=True` in Probes B1-B10, A10):**
  1. **JSON & quoted key-value PHI completely unredacted (`L78`, `L257-265`):** `_PHI_KV_RE` (`L78`) requires `(\s*[:=]\s*)([^\r\n,;}'\"]+)`, which fails on quotes around keys/values; `sanitize_json_value` (`L264`) ignores dict keys:
     - `sanitize_text('{"PatientName": "NGUYEN VAN A", "PatientID": "BN-9991", "dob": "1985-04-12"}')` -> unchanged (**0% redacted**).
     - `sanitize_text('PatientName: "NGUYEN VAN A"')` -> `'PatientName:<REDACTED_PHI>"NGUYEN VAN A"'` (scrubs only the space before `"`!).
     - `sanitize_text("patient_name='TRAN THI B'")` -> unchanged (**0% redacted**).
     - `sanitize_json_value({"patient_name": "NGUYEN VAN A", "dob": "1985-04-12"})` -> values **100% leaked**.
  2. **Vietnamese diacritics, international VN phones, prefixed CCCD, DICOM dumps (`L75, L81, L83`):**
     - `sanitize_text("Bệnh nhân: Nguyễn Văn A\nHọ và tên: Trần Thị B\nNgày sinh: 15/08/1988")` -> unchanged (**100% leaked**).
     - `sanitize_text("Contact: +84 90 123 4567 or +84-901-234-567")` -> unchanged (`_PHONE_RE` requires a `0` after `+84 `).
     - `sanitize_text("CCCD_012345678901 and ID-012345678901")` -> unchanged (`(?<![A-Za-z0-9._-])` blocks prefixed IDs).
     - `sanitize_text("(0010,0010) Patient's Name PN: NGUYEN^VAN^A")` -> unchanged.
  3. **Home-subdir, UNC, macOS `/private/var`, and space-containing paths (`L54-68, L231-240`):**
     - `sanitize_text(r"Path: \\ClinicServer\Patients\NGUYEN_VAN_A\cbct.dcm")` -> unchanged (UNC paths unhandled).
     - `sanitize_text(r"C:\Users\clinic\Desktop\NGUYEN_VAN_A\scan.txt")` -> `'<USER_HOME>\\Desktop\\NGUYEN_VAN_A\\scan.txt'` and `r"C:\Users\Dr Nguyen\Desktop\NGUYEN_VAN_A\scan.txt"` -> `'<USER_HOME> Nguyen\\Desktop\\NGUYEN_VAN_A\\scan.txt'` (`_HOME_PATH_RE` strips `C:\Users\<token>`, preventing `_WIN_ABS_PATH_RE` from scrubbing patient subpaths).
     - `sanitize_text("/private/var/folders/ab/cd/T/PATIENT_NGUYEN_VAN_A/scan.log")` -> unchanged (`e` in `private` fails `(?<![A-Za-z0-9_])` before `/var`).
     - `sanitize_text("/Volumes/Clinic Drive/NGUYEN VAN A/cbct.dcm")` -> `'<REDACTED_PATH> Drive/NGUYEN VAN A/cbct.dcm'` (stops at first space); `"/srv/patients/NGUYEN_VAN_A/scan.log"` -> unchanged.
  4. **`collect_git_info` quoted-rename forbidden-extension bypass & staged PHI (`L310-317`):**
     - `L310` runs `.strip('"')` **before** `.split(" -> ", 1)`. On `git status --short` line `R  "patient scan.dcm" -> "notes.txt"`, `parts[0]` becomes `Path('patient scan.dcm"')` with suffix `'.dcm"'` (not in `FORBIDDEN_EXTENSIONS`), leaking `R  "patient scan.dcm" -> "notes.txt"` verbatim into `git_commit.txt`. Staged `A  PATIENT_NGUYEN_VAN_A_notes.txt` also leaks unredacted into `git_commit.txt`.
  5. **Included `logs/` PHI filenames leaked into zip namelist, `manifest.json`, and stdout (`L441, L496-499, L578-589, L687-688`):**
     - A regular file `repo/logs/PATIENT_NGUYEN_VAN_A.log` is written as `extra/logs/PATIENT_NGUYEN_VAN_A.log` in the zip, recorded verbatim in `manifest.json`, and printed verbatim to stdout.
- **Required Fix:** Support quoted/JSON key-value pairs and PHI dict keys in `sanitize_json_value`, add Vietnamese diacritic labels + international `+84` phone forms + prefixed IDs + Windows UNC + `/private/var` + space-aware path scrubbing (preserving `<USER_HOME>` test contract while scrubbing patient segments under home), strip quotes per side after splitting `" -> "` in `collect_git_info` and scrub `_PHI_BASENAME_RE` in both git status lines and included archive member names.

### `P1-1` — `scripts/check_l6_data_readiness.py:400, 726, 895-905` (`P0-03` Incomplete Symlink Containment on Auto-Discovered Manifest / Meta / Margin Files)
- **Root cause:** `_safe_child_path()` (`L638-661`) and `_find_mesh_in_dir()` (`L664-676`) solidly block all tested traversal, drive/UNC, mixed-slash, null-byte, sibling-prefix (`data` vs `data2`), and symlink vectors. However, three auto-discovered files inside untrusted dataset directories bypass `_is_reparse_or_symlink` / `_safe_child_path`:
  - `L400` (`evaluate_group_b_sinus`): `manifest_path = p / "sinus_case.json"` is never checked for symlinks before `_read_strict_json(manifest_path)`.
  - `L726` (`evaluate_group_c_bite_scanbody`): `meta_path = folder / "meta.json"` is never checked for symlinks before `_read_strict_json(meta_path)`.
  - `L895-905` (`_resolve_margin_points_path` in Group D): auto-discovered `<stem>_margin.json`, `margin_points.json`, `<stem>_margin.npz` beside `prep_mesh_path` are returned without checking `_is_reparse_or_symlink(cand)`.
- **Exact Repro (Probe C1):** Creating symlink `prep_dir/margin_points.json -> sibling_dir/margin_points.json` and calling `l6._resolve_margin_points_path(prep_dir / "tooth.stl", None)` returns the symlinked path (`FOLLOWED=True`).
- **Required Fix:** Resolve/validate `sinus_case.json`, `meta.json`, and auto-discovered margin files through `_safe_child_path(...)` (rejecting symlinks/reparse points fail-closed).

### `P1-2` — `scripts/ivn_setup_clinic.py:18, 46-47` (`P1-05` Path Redaction Bypass on Spaces, UNC Paths, and Non-Listed POSIX Roots)
- **Root cause:** `_PATH_TOKEN_RE` (`L18`) uses `[^\s\"']+` (truncating at the first space) and omits Windows UNC (`\\server\share\...`) and `/Volumes/`, `/mnt/`, `/media/`, `/srv/`, `/data/`. Standard Windows clinic paths (`C:\Clinic Data\...`, `C:\Users\Dr Nguyen\...`) and macOS USB volumes (`/Volumes/...`) leak directory and patient segments to stderr on `OSError`/`ValueError`.
- **Exact Repro (Probe C5):**
  - `_sanitize_error_text(FileNotFoundError(2, "No such file or directory", "/Users/dr nguyen/Clinic Data/NGUYEN_VAN_A/cat.json"))` -> `"[Errno 2] No such file or directory: '<redacted_path> nguyen/Clinic Data/NGUYEN_VAN_A/cat.json'"` (`LEAKED=True`).
  - `_sanitize_error_text(FileNotFoundError(2, "No such file or directory", r"C:\Clinic Data\NGUYEN_VAN_A\cat.json"))` -> `"[Errno 2] No such file or directory: '<redacted_path> Data\\NGUYEN_VAN_A\\cat.json'"` (`LEAKED=True`).
  - `_sanitize_error_text(FileNotFoundError(2, "No such file or directory", r"\\ClinicServer\Patients\NGUYEN_VAN_A\cat.json"))` -> unredacted (`LEAKED=True`).
  - `_sanitize_error_text(FileNotFoundError(2, "No such file or directory", "/Volumes/ClinicUSB/NGUYEN_VAN_A/cat.json"))` -> unredacted (`LEAKED=True`).
- **Required Fix:** Reuse `ivn.seg_runner.sanitize_diagnostic_text` (already space/comma/parentheses-safe per `V2-63`) and extend coverage to Windows UNC and `/Volumes/`, `/mnt/`, `/media/`, `/srv/`, `/data/`.

## Non-Blocking Findings (`P2`: 4, `P3`: 4)
- **`P2-1` (`scripts/workstation_check.py:115-125` & `scripts/collect_logs.py:354-355`):** In `default_output_path()`, `base_dir = Path(os.environ.get("LOCALAPPDATA") or "")` evaluates `str(Path("")) == "."` which is truthy for `.strip()`. When `LOCALAPPDATA` is unset/empty on Windows, `default_output_path()` returns relative `PureWindowsPath('DIBIX Studio/logs/workstation_report.json')` in CWD instead of falling back to `Path.home()` (Probe C4; `L159` `OSError` fallback prevents crash on read-only CWD). Additionally, `collect_logs.py:354-355` still only auto-discovers `repo_root/scripts/workstation_report.json` and `repo_root/workstation_report.json` (disconnecting it from `workstation_check.py`'s new default output location), and `workstation_check.py:6` docstring is stale.
- **`P2-2` (`scripts/collect_logs.py:370-375`, `scripts/windows_smoke_bundle.py:155-156`, `scripts/clinic_preflight.py:357, 364, 375`):** Runtime non-finite float crashes under `allow_nan=False` & negative disk threshold bypass:
  - `collect_logs.py:370-375`: `workstation_report.json` with `{"ram_gb": NaN}` parses via `json.loads` and crashes `json.dumps(..., allow_nan=False)` with uncaught `ValueError` (`except json.JSONDecodeError:` does not catch it; Probe D3).
  - `windows_smoke_bundle.py:155-156`: `_sanitize_preflight_payload({"disk_free_gib": float("nan")})` preserves `nan`/`inf` (missing `math.isfinite`), crashing `json.dumps(..., allow_nan=False)` at `L529` (Probe C2).
  - `clinic_preflight.py:357, 364, 375`: `main(["--json", "--min-free-gib", "nan"])` crashes with uncaught `ValueError` at `L382`, and `preflight(min_free_gib=-5.0)` bypasses the low-disk guard (`0.1 GiB -> disk_ok=True, ok=True`; Probe C3).
- **`P2-3` (`scripts/check_l6_data_readiness.py:648, 659, 1130`):** (a) `_safe_child_path(case_dir, ".")` and `"./."` return `base_dir.resolve()` (`L659` allows `resolved == base_resolved`; strict child file resolution should require `base_resolved in resolved.parents`); (b) `L648` only blocks `:` at index 1, allowing NTFS Alternate Data Stream syntax (`vol.npz:ads`); (c) `L1130` still computes `"utf8_mode": bool(getattr(sys.flags, "utf8_mode", 0)) or os.environ.get("PYTHONUTF8") == "1"` (spoofable at runtime, inconsistent with `P2-04` fix in `windows_smoke_bundle.py:119`; Probe C1).
- **`P2-4` (`scripts/Launch_ImplantVN.bat:141-163`):** `:candidate` `for /f "tokens=2,3 delims=."` silently ignores a 4th dot-token (`Slicer 5.8.1.bad` accepted as `5.8.1`) and collapses consecutive dots (`Slicer 5..8` accepted as `5.8`), whereas `launcher.py:61-65` rejects both; tie-breaking two dated previews at the same version (`5.8.1-2025-05-01` vs `5.8.1-2025-06-15`) keeps enumeration-first (`0 LEQ 0`) instead of newer date like `launcher.py:70-72`.
- **`P3-1` (`scripts/run_release_gate.py:24, 26, 62-63`):** Uses stdout denylist regex `\bopen=([1-9]\d*)\b` instead of `check_wp_gate.py --require-exhausted` (`check_wp_gate.py:250`) or positive `open=0` evidence; empty stdout with exit 0 passes (Probe D2; noted `--exhaustion-status` preserves `test_v2_39_release_gate_and_canal_p2.py:127-135`).
- **`P3-2` (`scripts/Launch_ImplantVN.bat:127-128, 242` & `slicer/ImplantVN/ImplantVNLib/logic/launcher.py:70`):** `Launch_ImplantVN.bat:127-128` `if exist` matches directories; `L242` `--bundle-dir "%ARG_BUNDLE_DIR%"` breaks if `ARG_BUNDLE_DIR` has a trailing backslash (`\"` escaping in `CommandLineToArgvW`); both `launcher.py:70` and `Launch_ImplantVN.bat:156-158` rank odd-minor nightly previews (e.g. `Slicer 5.9.0-2025-06-01`) above stable `Slicer 5.8.1` (by design per "at the same version" comment).
- **`P3-3` (`scripts/clinic_preflight.py:346, 357`):** Rounds `free` to 1 decimal before threshold check, so `4.96 GiB` rounds to `5.0` and passes `MIN_DISK_FREE_GIB = 5.0` (Probe C3).
- **`P3-4` (`scripts/setup_windows.ps1:115-130`):** Filters `$SmokeTargets` via `Where-Object { Test-Path ... }` and silently skips pytest if `Count == 0` instead of failing closed like `windows_smoke_bundle.py`.

## Checklist Disposition
| Item | Target | Status | Notes |
|---|---|---|---|
| `P0-01` | `check_windows_readiness.py`, `check_portability.py`, `run_release_gate.py`, `setup_windows.ps1`, `windows_smoke_bundle.py` | **PASS** | `--strict` exits 1 on violations (advisory stays 0), `DEFAULT_TARGETS=("ivn","slicer","scripts")`, `open_exhaustion_items` fail-closed (`P3-1`, `P3-4` non-blocking). |
| `P0-02` | `scripts/collect_logs.py` | **FAIL** | Blocked by **`P0-1`** (symlink/traversal exfiltration bypasses) and **`P0-2`** (JSON/quoted/Vietnamese/UNC/home-subdir/git-rename/filename PHI leaks). |
| `P0-03` | `scripts/check_l6_data_readiness.py` | **FAIL** | `_safe_child_path` & `_find_mesh_in_dir` PASS; blocked by **`P1-1`** (symlinked `sinus_case.json`, `meta.json`, auto-discovered margin files) + `P2-3`. |
| `P0-06` & `P2-04` | `scripts/windows_smoke_bundle.py` | **PASS** | Missing/empty/`passed==0`/`skipped>0` all fail closed; `sys.flags.utf8_mode` non-spoofable (`P2-2` NaN guard non-blocking). |
| `P1-02..P1-06`, `P2-01`, `P3-02` | 5 CLI scripts, `workstation_check.py`, `ivn_setup_clinic.py`, `launcher.py`, `Launch_ImplantVN.bat`, `clinic_preflight.py` | **FAIL** | `P1-02`, `P1-03`, `P1-04`, `P1-06`, `P2-01`, `P3-02` PASS; blocked by **`P1-2`** (`ivn_setup_clinic.py` space/UNC/Volumes path leaks) + `P2-1`, `P2-2`, `P2-4`, `P3-2`, `P3-3`. |
