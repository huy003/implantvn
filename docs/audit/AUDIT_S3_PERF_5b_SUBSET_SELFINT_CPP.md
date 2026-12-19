# AUDIT — S3-PERF-5b-SUBSET-SELFINT-CPP (Step 5, independent)

- **Audited SHA:** `41ddb5605c9db44b3df85fa9fd1c7cdadc1a3830` (`team/S3-PERF-5b-SUBSET-SELFINT-CPP`)
- **Base:** `b47bd547ca6a445704fa19b0e2d563604212c954`
- **Auditor:** OpenAI Codex · codex1
- **Date:** 2026-12-19
- **Mode:** strict read-only audit. Only this report was written; no code or tests were changed and nothing was committed.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 1**

## Findings

| ID | Sev | Location | Finding | Recommendation |
|---|---|---|---|---|
| F-1 | P3 | `scripts/verify_win_rtx_ai_seg.py:605, 1187, 1858` | `check_windows_readiness.py --strict` exits 1 with three `SUBPROCESS_UTF8` findings (`cannot verify PYTHONUTF8=1`). The findings are in an untouched file outside the audited diff. The three subprocess calls pass explicit UTF-8 encoding/error options; this audit did not establish that the verifier's environment propagation inference is correct. | Review/update the Windows readiness checker or its targeted test so these subprocess sites can be verified. This does not block the audited subset kernel. |

No P0, P1, or P2 issue was found in the audited change.

## Checks

| Check | Result |
|---|---|
| `HEAD` equals requested SHA | ✅ `41ddb5605c9db44b3df85fa9fd1c7cdadc1a3830` |
| Diff against base contains only the five owned files | ✅ `_selfint_native.py`, `mesh_selfint.py`, `ivn_selfint.cpp`, `test_s3_perf_5b_subset_selfint_cpp.py`, `test_s3_perf_4b_5b_cpp_wiring.py` |
| Working tree initially clean; no changes to `tests/contracts/` or tracked binaries | ✅ |
| `git diff --check` | ✅ |
| Python 3.9 AST and bare-except scan across scoped Python files | ✅ |
| Strict C++17 compile (`clang++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror`) | ✅ zero warnings/errors |
| AddressSanitizer + UBSan harness: single-tree subset, dual-tree subset, and full-query regimes; 4 threads | ✅ zero memory/bounds/UB reports |
| Requested serial pytest command | ✅ `21 passed in 194.46s`; included parity and real mesh checks for `real_lower`/`real_upper` (venv Python, not PythonSlicer) |
| `scripts/check_portability.py` | ✅ `0 portability violations` |
| `scripts/check_windows_readiness.py --strict` | ⚠️ 3 findings, detailed as F-1 |

The subset parity tests compare counts, witness kinds, and canonical sorted face-pair sets against the pure-Python `ivn.mesh_selfint` implementation across adversarial fixtures, epsilon modes, duplicate/unsorted/full queries, and subset-size regimes. The required real mesh test ran against both available demo bundles, with 2% and 35% query subsets; the evidence is a normal venv pytest run, not a Slicer runtime validation.

**→ VERDICT: PASS (P0 0 · P1 0 · P2 0 · P3 1).**
