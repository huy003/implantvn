VERDICT: FAIL
Audited commit SHA: 1da2a1f | Main base SHA: bcc5efe | Findings: P0=0, P1=4, P2=3, P3=0
Runtimes: .venv Python 3.14.6 (host pytest: 41 passed, 1 failed) & headless PythonSlicer 3.9.10 (imports verified in AUDIT-V2116).
Gates: 4 new files only, 0 contract edits, 0 legacy branding, 0 duplicated regexes, merge-tree/AST3.9/portability/win-ready/wp-gate PASS.

### Blocking Findings (P1)
- **P1-1 (`tests/test_v2_116_guided_mouth_opening_and_drill_key_qc.py:36,1140,1283`) — `test_12[real_lower]` FAILS & `PythonSlicer` CLI crashes:**
  - Repro: host pytest fails `test_12[real_lower]` at `ivn/ios_close.py:715` (`IOSCloseError: vòng cắt ngược chiều nằm ngoài mọi vòng ngoài`); running file on `PythonSlicer 3.9.10` fails line 36 (`ModuleNotFoundError: No module named 'pytest'`).
  - Fix: guard `import pytest` / `@pytest.mark.parametrize` for standalone `__main__`; extract a clean open 2-manifold posterior crown ROI (dropping `real_lower`'s 1 pinch vertex -> `14008v/27436f`, passes `evaluate()` directly: `safe=PASS 5.059mm`, `col=FAIL -1.000mm`) so both `real_lower` & `real_upper` pass on `.venv` and `PythonSlicer`.
- **P1-2 (`ivn/drill_key_qc.py:846-850,866-872,1154-1155,1234-1235`) — Keyless mode (`drill_key_height_mm==0.0`, `s_hi==s_lo`) non-1-Lipschitz jump & pruning miss:**
  - Repro (both runtimes): flat tri on `s=10` (`R=3`, true `-3.0`) returns `-2.667` at identity (`axial_lb=0` prunes it) and jumps to `0.0` (`FAIL->PASS` in `15/16` `SE(3) 1000mm` poses); at identity, adding a `rho=2.5` tri prunes a `rho=0` piercing tri (`-3.0 -> -0.5`, `2.5mm` lost).
  - Fix: for `s_hi<=s_lo`, use continuous 1-Lipschitz 3D disk distance `hypot(max(rho-R,0), |s-s_lo|)>=0` everywhere (drop discontinuous negative `ds==0` / `s_hi<=s_lo` branches) and add keyless+mesh+`SE(3)` tests.
- **P1-3 (`ivn/drill_key_qc.py:739-827`) — Unwelded STL-soup inverted closed mesh & non-manifold duplicate faces bypass topology gate:**
  - Repro (both runtimes): welded inverted box (`8v/12f`) -> `MESH_TOPOLOGY_INVALID`, while unwelded STL-soup inverted box (`36v/12f`) & unwelded duplicate face -> `mesh_topology_valid=True, status=PASS`.
  - Fix: recenter & weld coincident vertices (`<=1e-9*max(1,scale)`) inside `_check_adjacent_mesh_topology` before `mesh_topology_report` and closed-component signed-volume checks.
- **P1-4 (`slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py:409-425`, `tests/test_v2_116...py:1213,1253`) — Duplicate `site_id` accepted (exact & NFC/NFD):**
  - Repro (both runtimes): `[qc("vùng_46"), qc("vùng_46")]` and NFC/NFD `[qc("vùng_46"), qc("vu\u0300ng_46")]` pass (`site_count=2`); `test_12:1253` itself passes duplicate `"R16"`/`"R46"`.
  - Fix: reject duplicate `unicodedata.normalize("NFC", site_id)` with `DrillKeyStepError("qc_results: DUPLICATE_SITE_ID")` and give `spec_col` distinct `site_id` (`f"{site_label}_col"`).

### Non-Blocking Findings (P2) & Verified Clean
- **P2-1 (`ivn/drill_key_qc.py:223-233,619-626,1376-1383`, `drill_key_step.py:308-315`) — Quantization half-step (`0.5e-12`) flips under `16x SE(3) 1000mm` (`12/16` at `x=3.5+0.5e-12`, `5/16` at `tilt=15+0.5e-12`):** apply uniform scale-aware ULP boundary tol `1e-9*max(1.0, abs(thr))` in both modules.
- **P2-2 (`ivn/drill_key_qc.py:484,491,1283,1291`) — Monkeypatching `StackSpec.validate`/`Thresholds.validate` bypasses `evaluate()` & `QC.validate()` (`PASS` with `sleeve_h=99>5`, `axis=(10,0,0)`, `r=-3`, `max_tilt=999`):** bind original validation helpers at import time in `drill_key_qc.py`.
- **P2-3 (`ivn/drill_key_qc.py:594`, `drill_key_step.py:285`) — Forged negative clearance `-2.5mm` accepted when `drill_key_height_mm=1.0` (`-H/2=-0.5mm`):** enforce `clr >= -min(R, 0.5*H) - 1e-9` (and `>= -1e-9` when `H==0`).
- **Verified Clean:** 3D KKT engine (`s_hi>s_lo`: 300 random tris `err<=1.78e-15`, `0.05mm` cusp, slab-straddling center, near-horiz `5e-13`, pruning exact), 14/14 malformed inputs, `EvilStr`/`@property`/`ReviewGraph` immutability, direct `ivn.phi_f06_guard` reuse (note: `RequestedProcedureID-Q7`/`QUAD1` live in shared `main` guard).
