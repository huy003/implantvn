# V2-150 DONE — Prosthetic Occlusal-Plane Cant, Midline-Shift, Curve-of-Spee & Arch-Symmetry QC (`BSP-M5-11 / BSP-M7-14`)

- Base SHA: `8d2f6fb` (`team/V2-150`)
- Status: COMPLETE (4 new files, 0 edits to existing files, 0 `tests/contracts/` edits, 0 legacy branding)
- Files:
  - `ivn/occlusal_plane_symmetry_qc.py`
  - `slicer/ImplantVN/ImplantVNLib/logic/occlusal_plane_symmetry_step.py`
  - `tests/test_v2_150_occlusal_plane_cant_and_arch_symmetry_qc.py`
  - `outputs/agent_mailbox/to_claude/V2-150_DONE.md`
- Core & Step Highlights: Exact centered TLS-SVD occlusal plane (`cant`, `pitch`, `plane_residual_rms_mm`), frontal midline shift/cant, bilateral sagittal Curve-of-Spee depth, contralateral FDI reflection RMS (`(11,21)..(18,28)` / `(41,31)..(48,38)`), `ivn.frames.assert_rigid` right-handed LPS frame validation (`1e200`/`1e-320` norm-safe), zero hardcoded clinical/vendor defaults, module-load-bound `ivn.phi_f06_guard` (0 `import re`), self-verifying `.validate()` + tamper/monkeypatch-proof chairside step (`ESTIMATED`/`draft_ai`/`requires_doctor_confirmation=True`/`phi_free=True`, immutable `ReviewGraph`).
- Verification:
  - `.venv` (Python 3.14.6): `30 passed, 0 failed, 0 skipped` (`tests/test_v2_150_occlusal_plane_cant_and_arch_symmetry_qc.py`, `ivn.__file__` in `V2-150`).
  - Headless `PythonSlicer` (Python 3.9.10): `15/15` checks PASS (`ivn.__file__` in `V2-150`), including `real_lower` & `real_upper` via `get_real_bundle`.
  - Static: Python 3.9 AST clean (3/3 `.py`), `check_portability.py` 0 violations, `check_windows_readiness.py` 0 findings.
- BSR_READ: `BlueSkyResearch` `x/kb/exhaust/shards/R-15_BlueSkyPlan_remaining_L3.jsonl:329,492`, `R-16_BlueSkyPlan_L23.jsonl:309,469`, `x/tech/functions.sqlite` (`BlueSkyPlan.exe!osg::COcclusalPlaneVisualizer` `0x140dc1720`/`0x140dc0650`, caller `0x140cebc70`, `COcclusalPlaneDragger` `0x140e356f0`/`0x140b79590`).
- OSS_READ: `opensource/SlicerAutomatedDentalTools/FlexReg_CLI/FlexReg_Method/orientation.py:1-109` (4-tooth heuristic unguarded `arccos`/`np.linalg.norm`), `opensource/SlicerAutomatedDentalTools/ASO_CBCT/SEMI_ASO_CBCT/SEMI_ASO_CBCT.py:1-120` (ICP orientation without quantitative occlusal-plane/Spee/symmetry QC).
- BSR_VS_OSS: Pure-Python analytical TLS-SVD + exact cranial LPS projection beats both BSR's manual OSG plane dragger and OSS's unclamped 4-tooth `orientation.py` by delivering deterministic `SE(3) 1000 mm`-invariant (<1e-11), `1e200`/`1e-320`-safe, fail-closed quantitative QC for cant, pitch, midline shift/cant, Curve of Spee, and bilateral symmetry RMS.
- GENERALIZATION: Verified analytic symmetric maxilla & mandible (`1.5 mm` Spee PASS), `5 deg` cant, `12 deg` pitch, `3.0 mm` shift, `6 deg` midline cant, deep `4.5 mm` & reversed `-1.0 mm` Spee, collapsed left quadrant, non-planar outlier, collinear/empty/unilateral arches, `16x SE(3) 1000 mm` invariance (<1e-11), 12x permutation invariance, scale-aware `1e-9` ULP boundaries, `1e200`/`1e-320` scale safety, forged `PASS`/`dataclasses.replace`/`EvilStr`/`@property`/monkeypatch rejection, NFC/NFD/NFKC dup IDs, zero-echo PHI/DICOM/F06 + Vietnamese (`Hàm dưới: răng 46`), and `ReviewGraph` immutability.
- REAL_CASES: Headless `PythonSlicer 3.9.10` (`get_real_bundle`) PASS on both anonymized bundles — `real_lower` (`234459` verts, `cant=6.51deg`, `pitch=13.47deg`, `shift=9.12mm`, `speeL=0.16mm`, `speeR=0.12mm`, `symRMS=13.21mm`, `resRMS=0.25mm`, `se3_drift=3.34e-13`) and `real_upper` (`174239` verts, `cant=2.13deg`, `pitch=3.02deg`, `shift=16.65mm`, `speeL=0.81mm`, `speeR=0.20mm`, `symRMS=4.00mm`, `resRMS=0.32mm`, `se3_drift=6.08e-14`), both emitting valid `allow_nan=False` `ESTIMATED`/`draft_ai` diagnostics.
