VERDICT: FAIL
Audited Commit SHA: cc68fb19
P0: 0 | P1: 2 | P2: 1 | P3: 0

# AUDIT-V2152R · Delta Audit of `team/V2-152` R2 (`cc68fb19`)

**Hold merge.** R2 (`cc68fb19`, HEAD `6edee744`) cleanly closes prior **P0-1, P1-1, P1-2, P1-5, P1-6, P2-1, P2-2, and P3-1** with zero loosened negative controls and zero contract edits. However, two prior P1 security/integrity closures remain incomplete (**P1-1** `#134 ReviewGraph`/`_AuditLogList` hardening and **P1-2** F06/DICOM identifier filtering), plus one radial placement edge case (**P2-1**). All open findings reproduced identically on `.venv` Python 3.14.6 and headless `PythonSlicer` 3.9.10.

## Prior `AUDIT_V2152` Closure Matrix

| Prior ID | Status | R2 Verification Summary |
|---|---|---|
| P0-1 | CLOSED | Clips both sleeve exit and crest (`[0, api_to_crest_axial]`), checks radial span connectivity, requires non-None span (`Unknown radial irrigation path`), caps width at `2πr_out` (`360°`, `18π mm²`), rejects `0×0` even with zero thresholds. |
| P1-1 | CLOSED | Binds `drill_key_height_mm` and `drill_stop_to_tip_mm`; `21.5 mm` PASS (`1.5 mm`), `23.5 mm` FAIL (`-0.5 mm`, `DRILL_STOP_PLAN_MISMATCH`), `19.5 mm` short stop FAIL with zero clearance credit; `stop <= key` raises. |
| P1-2 | CLOSED | Rejects `guided_sleeve_height_mm > sleeve_len` (`H=10` on `5 mm` sleeve raises) and off-axis/coronal `bone_crest_entry_lps` (`(12,0,0)` raises); 36 SE(3) rigid poses at 1000/3000/5000 mm keep max scalar drift `3.233e-13`. |
| P1-3 | PARTIAL → **R2 P1-1** | Original 11 probes blocked; 4 new structural/descriptor gaps remain open in `_verify_review_graph`. |
| P1-4 | PARTIAL → **R2 P1-2** | `sitehu*`, `d1/2bone`, `x.a.m_850`, `R46Xam850`, `0x0010\|0x0020` blocked with 0 echo; sibling HU and non-`0010` DICOM tags still pass with `phi_free=True`. |
| P1-5 | CLOSED | Mixed cases (`A1` + `B2`, and `A1` + `a1`) rejected before aggregation. |
| P1-6 | CLOSED | Patching both `C._boundary_tol` and `W._boundary_tol` to `100.0` no longer bypasses `f.validate()` or `D(f)`. |
| P2-1 | CLOSED | Strict signed vital clearance (`1.0 - 5e-10` and `1.0 - 1e-15` FAIL against `0.0`; exact `0.0` PASS). |
| P2-2 | CLOSED | NFKC + casefold + Unicode dash normalization (`imp-46`, U+2010/2011/2013/2014/2212/FF0D) rejects duplicate sites. |
| P3-1 | CLOSED | Concrete NumPy int/float scalars (`float64`, `float32`, `int64`, `int32`, `uint16`) and 0D `ndarray` accepted; `bool_`, `timedelta64`, `complex128`, custom `float` subclass rejected. |

## Open Blocking Findings

### **P1-1 · `#134 ReviewGraph` / `_AuditLogList` verification still fails open**
- **Location:** `slicer/ImplantVN/ImplantVNLib/logic/irrigation_drill_stackup_step.py:73-127` (against `ivn/review.py:88-110, 236-263`).
- **Evidence (reproduced on Python 3.14.6 and PythonSlicer 3.9.10):** Starting from a valid `g = review.ReviewGraph()`, `irrigation_drill_stackup_diagnostics(q, review_graph=g)` still returns `PASS` under all of the following mutations:
  1. **Extra keys in raw `_AuditLogList.__dict__` (`W:116-118`):** `g._log_entries.extra = 1` passes because `W:117` checks `log_state.get("_owner") is not graph` instead of requiring exact key set `set(log_state) == {"_owner"}` with plain `str` keys.
  2. **Non-builtin MRO pinning ignores deletions and non-descriptor edits (`W:94-105`):** The loop only inspects current `vars(base).items()` and only rejects changed attributes having `__get__`/`__set__`/`__delete__`. Consequently, `del review._AuditLogList.__delitem__`, `del review.ReviewGraph.add`, `review._AuditLogList.__delitem__ = None`, `review._AuditLogList.__len__ = None`, `review._AuditLogList.__iter__ = None`, `review._AuditLogList.__getattribute__ = None`, `review.ReviewGraph.add = None`, and `review.ReviewGraph.tampered = 123` all pass.
  3. **Uninspected `_log_entries` / `_events` contents (`W:113-118`):** `_verify_review_graph` never inspects entries via built-in `list.__len__`/`list.__iter__`; `list.append(g._log_entries, object())` and `g._events.append(object())` both pass.
  4. **Unconstrained non-artifact `ReviewGraph` fields (`W:119-126`):** `_artifact_specs`, `_chain_bindings`, and `_version_bump_ns` check `type(...) is dict` without plain-key/structure validation (`EvilStr` keys pass); `_retired_decision_seals = {object()}` passes; `_graph_nonce = ""` passes (vs 32-hex `os.urandom(16).hex()` in `ivn/review.py:245`); and `g.a["wrong_key"] = Artifact("root", ...)` (key/id mismatch) passes.
- **Note on Python 3.9.10 compatibility:** Both `object.__getattribute__(log, "__dict__")` and `list.__getattribute__(log, "__dict__")` return `{"_owner": graph}` cleanly on Python 3.9.10 and 3.14.6; pinning exact `vars(base)` equality (keys + `is` identity) and exact MRO tuples for non-builtin classes closes both descriptor and non-descriptor/deletion tampering.

### **P1-2 · F06 / DICOM identifier guards still pass sibling glued HU markers and non-`0010` DICOM tags**
- **Location:** `ivn/irrigation_drill_stackup_qc.py:67, 79-91`, `slicer/ImplantVN/ImplantVNLib/logic/irrigation_drill_stackup_step.py:139-145` (shared gap with `ivn/phi_f06_guard.py:588-592`).
- **Evidence (reproduced on Python 3.14.6 and PythonSlicer 3.9.10):** `_GLUED_F06 = re.compile(r"sitehu|d[1-5]bone")` hardcodes only `sitehu` from prior `AUDIT_V2152`. All of the following pass `site_id`, `case_id`, AND `case_tag` and are echoed into JSON diagnostics with `phi_free=True`:
  - **Sibling glued lowercase HU markers:** `jawhu_850`, `jawhu`, `cresthu_700`, `ridgehu850`.
  - **DICOM group/element tags:** `0x0002|0x0003`, `0x3006,0x0024`, `0002|0003`, `3006,0024`.
- **Zero-echo & Vietnamese controls verified:** All rejected tokens (`sitehu*`, `0x0010|0x0020`, `d1/2bone`, `x.a.m_850`, `R46Xam850`) raised with **0 echoed substrings** on both runtimes. Clean Vietnamese controls (`Răng-46`, `Hàm-dưới-46`, `Vị-trí-46`, `Khay-hướng-dẫn-1`, `Trụ-46`, `Ống-dẫn-46`) all passed cleanly on both runtimes; generalized HU/DICOM rejection must preserve clean Vietnamese words (e.g., `hướng`).

## Non-Blocking Findings

### **P2-1 · Radial connectivity check accepts centers inside lumen (negative radius) or arbitrarily remote centers with oversized span**
- **Location:** `ivn/irrigation_drill_stackup_qc.py:677-683`.
- **Evidence:** `connected` checks `rho > 0.0 and span > 0.0 and rho - span/2 <= r_in + tol and rho + span/2 >= r_out - tol` without bounding `rho` relative to the wall/collar or requiring `rho - span/2 >= 0`. Both `vent_center_lps=(1e-6, 0.0, 2.0), vent_clear_radial_span_mm=10.0` (center inside lumen, inner bound `-5.0 mm`) and `vent_center_lps=(1000.0, 0.0, 2.0), vent_clear_radial_span_mm=2000.0` (1 m off-axis) return `PASS` with `effective_vent_open_area_mm2 = 9.0`.

## Verification Summary

- **Worktree & git hygiene:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2152` at HEAD `6edee744` (`cc68fb19` + preserved `docs/audit/AUDIT_V2152.md`); `main` (`9d91bb54`) already merged (`f57690ae`). `tests/contracts/` edits: `0`. `git diff --check main...HEAD`: clean. Test diff removed 5 lines only (extending 8→9 canonical failure modes; zero loosened negative controls).
- **`.venv` Python 3.14.6:** `pytest -q -n 1 tests/test_v2_152_irrigation_and_drill_stackup_qc.py` → **35 passed** in 11.62s (0 skipped); independent adversarial probe verified closures + P1-1/P1-2/P2-1.
- **Headless `PythonSlicer` 3.9.10 (cached pytest 8.4.2, zero installs):** `pytest -q -o addopts="" tests/test_v2_152_irrigation_and_drill_stackup_qc.py` → **35 passed** in 23.51s (0 skipped); independent adversarial probe reproduced all closures + P1-1/P1-2 identically.
- **Static & WP gates:** Python 3.9 AST parse `3/3` OK; `check_portability.py ivn slicer scripts` → `0` violations; `check_windows_readiness.py ivn slicer scripts` → `318 files, 0 findings`; `check_wp_gate.py --wp V2-152 --base main` → `OK`.
- **Verification tier:** Synthetic unit/adversarial tests + local headless demo smoke (`real_lower`, `real_upper` mesh centroids with synthetic dimensions) under UTF-8 env only — **not** Slicer GUI, Windows runtime, measured fluid-flow, or clinical validation.
