VERDICT: FAIL

Audited Commit SHA: faefe988
Main Base SHA: 928757dd
Finding Counts: P0: 1 | P1: 2 | P2: 2 | P3: 0

# AUDIT-V2171R2 · V2-171 R3

**Withhold sign-off.** The original reproductions now pass their controls. Both runtimes reproduced the five remaining issues below with synthetic inputs. Counts reflect current severity.

## Open findings

- **P0-1 · Identifiers still persist.** `ivn/phi_f06_guard.py:191–197,519–558` exempts an entire note based on words elsewhere in it. Both revisions block `duong van a`. Adding the prefix `đường dẫn ` makes R3 accept it in EKB, unlock JSON and XNav QC and disk verification. The same probes rejected it at `21b72d55`. Also, `nguyen_gia_a` is blocked, yet `01nguyen_gia_a` and `nguyen_quynh_a` survive in verified EKB, unlock JSON, exported XNav JSON and tar. Mesh QC passes and XNav reports `phi_free=True`. Notes also accept `^John`. Scope exceptions to matched tokens, reject PN separators and restrict IDs to issued pseudonyms.
- **P1-1 · Existing shifted masks survive upgrade.** `ivn/seg_runner.py:215,2035,2291–2304` retains `seg_runner.v1`. Using the prior audit's five-label fixture and injected parser, populate an empty cache with the actual `21b72d55` runner at offset 348. Correct the file to 352 and rerun R3 with the same volume and model. R3 returns `from_cache=True`, all five IDs and **48 differing canal voxels** against the 24-voxel reference. Fresh R3 rejects nine invalid offsets before decoding or caching. Offsets 352 and 368 give zero differences. Invalidate pre-fix entries.
- **P1-4 · Research-only checks remain inconsistent.** In the preset, set `values["xnav.image_position_mm"].source` to `APPROVED FOR SURGERY` or `CLINICALLY APPROVED`. Both reach the exported assumption and tar alongside `not_approved`. Both verifiers pass. Removing `roundtrip_check.label` or the assumption text passes standalone QC only. Use controlled assumption text and share required-field checks across verifiers (`ivn/xnav_case_export.py:181–204,370,785–790,1645–1664`). The original claim and false confirmation are blocked.
- **P2 · Allowlist provenance after P1-2.** Authorization and SHA-256 now use one read. A link swap immediately afterward denies the replacement-only reviewer. For the original reviewer, `ivn/knowledge/store.py:564–604` resolves the absolute path after the swap and records `replacement.json` with the original file's hash. The ledger verifies. Bind the recorded path to the same snapshot.
- **P2-2 · Invalid UTC passes diagnostic schema QC.** Default QC and disk reject invalid timestamps. With `require_phi_free=False`, `2026-02-29T12:00:00Z` and a `+01:00` timestamp yield `PASS`, `schema_passed=True`, `phi_free=False`. Validate UTC independently of PHI policy (`ivn/xnav_case_export.py:1009–1012,1592–1599,1620–1624,1986`). Non-string scalars and containers are rejected. Valid UTC and null pass.

## Closed controls and verification

- **P0-2** rejected altered USTAR owner names, IDs, mode, time and extra bytes. **P1-3** rejected 12 control/separator cases without corrupting the ledger and split only on LF. **P1-5** rejected missing or non-mm Navident units in both verifiers and direct round-trip. **P2-1** rejected altered boilerplate even after redirecting `PRESET_PATH`. **P3-1** used one cold read, N event hashes and zero list deep copies for N = 8, 16, 32 sequential proposals. Independent `verify()` rehashed N events. Verification, records and append detected same-size tampering.
- Original PN, SimpleITK and lowercase vectors were blocked without echo. Guarded runs imported this worktree on Python 3.14.6 and headless PythonSlicer 3.9.10. Shared `.venv` pytest passed 86 hotfix and 1,532 related tests, with 9 VTK skips. Live Slicer VTK distance was 1.0 mm as expected.
- Both runtimes passed `slicer_nav_export_check.py` for local `real_lower` and `real_upper`, including 20 negative checks per bundle. Simulated poses on macOS only. No Windows workstation or clinical validation.
- `team/AUDIT-V2171` HEAD `faefe9883f5180625d3d353b004f7596d2c44bb8`, main `928757dd01144f9950eb90e3f8da7af38fe58816`. Zero contract edits in `21b72d55..faefe988` and `main...HEAD`. Clean merge-tree `446f9c9144c46b57d838fe673612b6d18ef32d88`. Portability, Windows readiness, diff whitespace, Python 3.9 AST (8 delta and 17 branch files) and WP gate passed.
