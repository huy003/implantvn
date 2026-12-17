VERDICT: PASS
Audited Commit SHA: 473c4db9
P0: 0 | P1: 0 | P2: 0 | P3: 0

# AUDIT-V2107R5 · V2-107 delta sign-off

R4 finding **P1-1R2 closed** for the requested matrix. All 12 inputs failed closed with zero payload echo in every runtime and tree combination.

## Repository

- `HEAD` = `team/V2-107` = `473c4db9cecd8c771617bf4402c920654f91640a`. Zero contract edits since `e8955f55` or branch base. `git diff --check` clean for worktree, R4 delta and `main...HEAD`.
- `git merge-tree --write-tree main HEAD` succeeded against `3f661905`, tree `dbf1ae62e188669313afa5cacb46b423fcf6add9`. No checkout or merge. Probes loaded Git blobs in memory, including `phi_f06_guard.py` at `f45726cb` on HEAD and `f383d296` on projection.

## Independent replay

- F06 inputs were `x.a.m_850`, `SITE-X.A.M-850`, NFD of `x.á.m_850`, `Ｘ．Ａ．Ｍ＿８５０`, `850x.a.m`, `850 x.á.m` and `850-X.A.M`.
- DICOM inputs were `0010,0x 0010`, `0010,0x_0010`, `0x0010, 0x 0010`, `0x 0010, 0x 0020` and `0x0010|0x0020`.
- Each run checked `sleeve_id` at spec construction, evaluation with a modified spec, QC validation and diagnostics with matching modified outer and nested IDs. Only diagnostics accepts `case_tag`, tested separately with clean QC.
- All 240 calls raised the expected `SleeveFitQCError` or `GuideSleeveQCError`. No input appeared in exception details, captured output or warnings.
- All 10 controls passed verbatim in both fields with `overall_status="PASS"` and `phi_free=True` on all four runs. Controls included `exam_123`, `IMP-46`, `R46-Sleeve`, `Chụp thử 1`, `Phục hình thử 2`, plus NFD of both Vietnamese labels and of `Hàm dưới: răng 46`, `Hàm trên: răng 16`, `Vùng răng 46: máng hướng dẫn`.

## Verification

| Runtime | HEAD rejections | Projected rejections | Full V2-107 pytest module on HEAD (`-n 1`) |
| --- | --- | --- | --- |
| .venv 3.14.6 | 60/60 | 60/60 | 109 passed, 0 skipped, 71.02 s |
| Headless PythonSlicer 3.9.10 | 60/60 | 60/60 | 109 passed, 0 skipped, 108.67 s |

- Both imported `AUDIT-V2107/ivn`. Slicer used existing external pytest 8.3.5, xdist 3.6.1 and execnet 2.1.1. No packages installed.
- Both passed `check_wp_gate.py --wp V2-107 --base main`, `check_portability.py` (0 violations) and `check_windows_readiness.py` (302 files, 0 findings). Slicer gate rerun with Command Line Tools Git verified all nine changed paths after the default Git launcher failed under Rosetta.
- **Tier** · macOS headless analytical tests and local `real_lower` / `real_upper` smoke on both runtimes with UTF-8 locale and demo bundles. Synthetic collars in estimated bundle poses passed intact and failed with a 0.1 mm slot. ESTIMATED / draft_ai only. No GUI, native Windows or clinical validation.
