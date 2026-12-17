VERDICT: PASS

# AUDIT-V2109R — Independent Re-Audit of `V2-109 R2` (`Carbon High`)
- **Audited commit SHA:** `6ec7cbb` | **Main base SHA:** `e236f53` | **Branch:** `team/AUDIT-V2109`
- **Severity Counts:** `0 P0 · 0 P1 · 0 P2 · 2 P3` (ALL 6/6 `AUDIT-V2109` findings CLOSED)
- **Scope & Gates (PASS):** Exact 4 NEW V2-109 files (`ivn/occlusal_clearance_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/occlusal_clearance_step.py`, `tests/test_v2_109_dual_arch_occlusal_and_restorative_space_qc.py`, `outputs/agent_mailbox/to_claude/V2-109_DONE.md`) + prior `docs/audit/AUDIT_V2109.md`; `0` edits to existing files/`tests/contracts/`; `0 legacy ortho branding`; clean `git merge-tree --write-tree main HEAD` (`40a26fb5`); `AST_39_OK`; `check_portability` (`0 violations`); `check_windows_readiness` (`0 findings`); `check_wp_gate --wp V2-109 --base main` (`OK`).
- **Dual-Runtime Verification (imports verified strictly inside `AUDIT-V2109`):**
  - `.venv 3.14.6`: `pytest -q -n 1 --tb=short -rs tests/test_v2_109*.py` -> **`24 passed in 1.43s`** (`0 failed`, `0 skipped`).
  - `PythonSlicer 3.9.10`: `real_lower` (`f=4046`, `n_cyl=245`, `min=6.624`, `mean=8.235`, `tilt=2.84°`, `PASS`, `SE(3)=5.60e-14`, `0.018s`) & `real_upper` (`f=1352`, `n_cyl=71`, `min=7.151`, `mean=8.026`, `tilt=20.69°`, `PASS`, `SE(3)=1.17e-13`, `0.007s`); `ReviewGraph` 100% immutable.

## Verification of All 6 Closed `AUDIT-V2109` Findings (Both `3.14.6` & `3.9.10`)
- **P1-1 CLOSED:** Pure vertical wall (`h=2..10`, 20/20 `SE(3) 1000mm` `FAIL`, `min_err <= 6.0e-14`), penetrating vertical wall (`h=-3`) + `h=9` plane (20/20 `FAIL` + `OPPOSING_CONTACT_INTERFERENCE`, `min_err <= 6.4e-14`), near-vertical `dv in {1e-13..1e-9}` (`FAIL`), partial-chord walls (`FAIL`), exterior tangent flat/vertical walls (20/20 `UNKNOWN`).
- **P1-2 CLOSED:** All 45/45 prior PHI/DICOM/Unicode/`Me`/`Mc`/Cyrillic-Greek-IPA homoglyph/F06 bypasses blocked in BOTH modules (`0` echo, `__cause__ is None`), and all 13/13 clean IDs (`IMP-46`, `QUAD1`, `QUAD_1`, `CAD2`, `MOD1`, `END4`, `ID_1`, `huấn_luyện_mô_hình`, `thu_nghiem_1`, `chu_vi_1`, `adobe`, `SITE_LOWER_36`, `real_lower`) PASS.
- **P2-1 CLOSED:** Self-intersecting closed top-funnel piercing to `h=1.0 mm` raises `OcclusalClearanceError` at identity & `SE(3) 1000mm`; valid convex tilted single/2-box closed meshes & open IOS opposing shells pass cleanly.
- **P2-2 CLOSED:** Strict `min_v <= mean_v <= max_v` (`+5e-13` / 1-ULP violation rejected) and `fp_area == 0.0 => tilt_v == 90.0` enforced in BOTH `.validate()` and monkeypatched step mirror.
- **P2-3 CLOSED:** `10**400` and `2**63` (`list`, `object` ndarray, `uint64` ndarray) raise `OcclusalClearanceError` cleanly (`__cause__ is None`).
- **P3-1 CLOSED:** Steep `dv=1e-10` long wall (`h=2..10`) yields exact `mean_vertical_space_mm = 6.000000000000` on both runtimes.

## Non-Blocking Notes (`2 P3`)
- **P3-1R (`ivn/occlusal_clearance_qc.py:1294,1411`):** On a measure-zero quad crafted dead on `|det2| == 1e-10` (`dv=1e-11`), `SE(3) 1000mm` noise splits triangles across `|det2|<=1e-10` vs `area_uv<=1e-12`, shifting `mean` (`4.43..7.57`) while `min` (`err<=9e-14`), `tilt=90°`, and `status=FAIL` remain 20/20 invariant.
- **P3-2R (`ivn/occlusal_clearance_qc.py:286`, `occlusal_clearance_step.py:228`):** Colon-separated `"SITE_D:2"` passes (matching repo canonical `ivn/phi_f06_guard.py:285`; standalone `"D:2"` is blocked). Future polish: import `ivn.phi_f06_guard` directly.
