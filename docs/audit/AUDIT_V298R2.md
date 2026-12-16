VERDICT: PASS

# Independent Cross-Model Re-Audit — `AUDIT-V298R2` (`V2-98` R3 @ `8ad22e7`)
- **Counts:** `P0: 0 | P1: 0 | P2: 0 | P3: 1` (all blocking `P1` and prior `P2` findings closed; ready to merge).
- **Scope & Static Gates (ALL PASS):** Exact 9 allowed files + `docs/audit/AUDIT_V298*.md`, `0` `tests/contracts/` edits, `0` binary files, `0 legacy ortho branding`, clean `git merge-tree --write-tree main HEAD` (`5189a7eb654ce8f7ff144837fd3107681c739410`); `AST_39_OK 8`, `check_portability.py` (`0`), `check_windows_readiness.py` (`0` / 267 files), `check_wp_gate.py --wp V2-98 --base main` (`OK`).
- **Bare `pytest` (`P3-1` CLOSED):** `env -u PYTHONPATH pytest -q -n 1 --tb=short tests/test_v2_98*.py tests/test_v2_95*.py tests/test_v2_94*.py` -> **`96 passed`** (`0` failed, clean collection without manual `PYTHONPATH`).
- **Dual-Runtime Verification (in-worktree `ivn` & `ImplantVNLib` confirmed on BOTH `.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  1. **`P1-1R` CLOSED (`ivn/bite.py`):** Stepped/chamfered `360°`-collared scanbody (`r_post=3.0, r_collar=2.2, h_collar=3.0, h_post=9.0`) with symmetric (`y_apex=0`) & asymmetric (`y_apex=0.5 mm`) kinked V-bevels `15°/30°/45°/60°/90°` across identity + 6 `SE(3) 1000 mm` poses -> **`0/70` leaks, `0` normal flips** on BOTH 3.14.6 & 3.9.10. Commercial `Dess Scanbody.ctm` (`r=2.9948, area=12.293, rms=0.00116`) & `Dess Scanbody-remeshed.ctm` (`r=2.9825, area=9.966, rms=0.00666`) STILL `PASS` identically at identity & `SE(3) 1000 mm` on BOTH runtimes.
  2. **`P1-2R` CLOSED (`ivn/nav_export.py`, `reslice_measure_step.py`):** All `12/12` payloads (`SITEDOB=20000101`, `SITEMRN88991`, `CASEDOB=20000101`, `casedob=20000101`, `casemrn=8899`, `MYFULLNAME=NGUYEN`, `MYNAME=NGUYEN`, `SITECCCD=12345678`, `AccessionNumber-TEST`, `StudyID-SYN`, `SITEhu_850`, `SITEd2`) blocked with **`0` echo** on BOTH modules & runtimes; clean IDs (`IMP-46`, `site_16`, `XNav_F1`, `adobe`, `"huấn_luyện_mô_hình"` on `reslice_measure_step`) all `PASS`.
  3. **Real Cases (headless `PythonSlicer 3.9.10`):** `real_lower` (`UNKNOWN, h=4.836, nav=PASS`), `real_upper` (`UNKNOWN, h=10.754, min_w=4.889, nav=PASS`).

## Non-Blocking Advisory Note (`P3`)
- **`[P3-1]` (`ivn/nav_export.py:1386`, `reslice_measure_step.py:454`):** The `(?<![0-9])d[\s_.-]*[1-4](?![A-Za-z0-9])` clause is fail-closed (0 leaks) but also rejects clean underscore/dash IDs ending in `d` before `1–4` (e.g. `QUAD_1`, `ID_1`, `CAD_2`, `SITE_ID_4`); tightening the separator inside that unanchored branch to `(?<![0-9])d[1-4](?![A-Za-z0-9])` would still block `SITEd2` without false-positiving `QUAD_1`/`ID_1`.

*Verification level: headless dual-runtime (`Python 3.14.6` + `PythonSlicer 3.9.10`), real CBCT bundles + in-memory commercial `.ctm`; no Slicer GUI launched.*
