# Independent audit — S3-DOD4 bone graft / reduction simulator

**Audited revision:** `1b84143927dc5fc832e9aad503c84f82b069ea97`  
**Scope:** `ivn/bone_graft_reduction_sim.py`, `tests/test_s3_dod4_bone_graft_reduction_sim.py`  
**Audit mode:** read-only on source/tests; only this report was written.

## Scope and hygiene

- `HEAD` exactly matches the requested SHA. Relative to `main`, the change set is exactly the two specified added files; no `tests/contracts/*` paths changed. Worktree was clean before the report.
- Module AST parses with Python 3.9 grammar; the required test also checks its imports and rejects bare `except` handlers. No source/test edit was made during audit.
- The new module is clean-room geometric code: the reviewed OSS files provide analogous safety conventions, while the BSR dossier records no sinus/graft/reduction-plane algorithm to port. No verbatim OSS implementation was identified in the inspected source.

## Behavioral checks

- **Mask immutability:** tests pass with read-only masks and assert unchanged source masks and fresh result masks; voxel/volume conservation is checked.
- **SE(3):** tests apply a nontrivial 3D rotation and translation to the affine and all LPS inputs for all three public functions, then compare counts, volumes, profile measurements, recommendations, and flags. A separate large tangential plane-origin slide probe also passes.
- **Analytic volumes:** cylinder reduction and hemisphere dome fixtures each stay below 2% relative error. Additional box/frustum, clipped cavity, paraboloid, cylinder dome, and oblique-profile fixtures pass.
- **Thresholds and fail-closed behavior:** the socket test recommends graft at a buccal gap `>= 2.0 mm` and returns below-threshold below it. Sinus elevation strictly `> 10.0 mm` sets `MEMBRANE_PERFORATION_RISK`. Reduction with hazard distance `< 2.0 mm` sets `HAZARD_BREACH`; residual height `< 8.0 mm` sets `INSUFFICIENT_RESIDUAL_BONE`; missing hazard points and missing intersections remain `UNKNOWN`/non-passing. Boundary equality and independently overridden thresholds are exercised.
- **PHI/F06:** summary payloads are JSON-serializable and marked `phi_free`; generated strings and flags are scanned for explicit PHI and DICOM tags. Identifier validation rejects patient-like, HU, and density-class identifiers. The module exposes geometric estimates only and no HU/density classification output.

## Independent provenance cross-check

- BSR: reviewed `x/kb/K5_sinus_graft_bone_dossier.md`, `docs/research/R-08_bsr_exhaustion_part1.md`, relevant `functions.sqlite` metadata/function names, `x/tools/output/`, and the archive listing through `bsdtar`. The recorded BSR conclusion is negative evidence for a sinus/graft/reduction-plane formula; the observed 2 mm nerve-clearance convention is separately cited, not represented as a graft algorithm.
- OSS source inspected: `dentistry-implant-planner/dentistry/plan_safety.py`, `dentistry-implant-planner/dentistry/ridge.py`, `Dental-CBCT-Viewer/src/core/safety.ts`, and `Dental-CBCT-Viewer/src/core/guideValidate.ts`. Their safety-margin and FOV-refusal conventions support comparison only; no matching graft-volume implementation was found.

## Commands

```text
PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts='' -q tests/test_s3_dod4_bone_graft_reduction_sim.py
.....................                                                    [100%]
21 passed in 1.16s

/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py
OK: 0 portability violations found.
```

## Finding counts and verdict

| Severity | Count |
|---|---:|
| P0 | 0 |
| P1 | 0 |
| P2 | 0 |
| P3 | 0 |

**VERDICT: PASS (0 P0 & 0 P1).** Verification is synthetic/code-level only; this audit does not claim execution in Slicer on `real_lower`/`real_upper` or clinical acceptance.
