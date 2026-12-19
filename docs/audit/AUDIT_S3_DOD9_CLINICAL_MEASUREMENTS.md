# Independent audit: S3-DOD9 clinical measurements

**Audited revision:** `57e8edb0cecfa8c9aa226ff3585b34bc29d8c35a`  
**Scope:** `ivn/clinical_measurements.py`, `tests/test_s3_dod9_clinical_measurements.py`  
**Verdict: PASS (0 P0, 0 P1; 1 P2, 0 P3).**

## Scope and repository checks

- `HEAD` exactly matches the requested SHA. `main...HEAD` has exactly two added files: the implementation and its unit test. No files under `tests/contracts/` changed. The starting worktree was clean.
- Both scoped files parse with Python 3.9 grammar. AST inspection found zero bare `except` handlers. The `except:` text found by grep is only a test assertion string.
- No source or test files were changed during this audit. This report is the only audit artifact.

## Verification

- Requested targeted test command: **67 passed** in 21.41 s.
- `scripts/check_portability.py`: **OK**, 0 portability violations.
- Analytic tests cover Euclidean ruler values, `atan2` angle values and near-degenerate precision, point-to-polyline projection (including endpoints, duplicate vertices, and ties), clearance boundaries, mandibular/maxillary and oblique ridge projections, and fail-closed invalid inputs.
- Randomized rigid transforms exercise rotations plus translations up to 10,000 mm for all measurement types. Scalars and safety boundaries remain invariant; undo restores the exact prior serialized state, redo restores the transformed state, and inverse transforms recover ruler coordinates within `1e-9` mm.
- Annotation tests exercise bounded undo/redo, history clearing, failed-operation state preservation, strict JSON round trips, and PHI/F06 rejection with zero-echo checks.

## Cross-ecosystem review

- BSR findings in `docs/research/R-08_bsr_exhaustion_part1.md` §2 and `docs/research/R-14_blueskyplan_deep_l3.md` §5.2 identify the 3D ruler as Euclidean and the angle as `atan2`; ImplantVN deliberately uses the view-independent `[0, 180]` angle and rejects degenerate vectors. The BSR evidence is indexed in `/Users/dinhphuhuy/Desktop/blue/x/kb/coverage_manifest.json` and `/Users/dinhphuhuy/Desktop/blue/x/kb/exhaust/shards/R-14_BlueSkyPlan_L3.jsonl`; `x/tech/functions.sqlite`, `x/tools/output/`, and the archive `/Users/dinhphuhuy/Desktop/blue/01_Original_Archive-004.7z` were present. The dossier reports the relevant function addresses as `BlueSkyPlan.exe!0x140ee6930`/`0x140ee7d50` for distance and `0x140ee0bc0`/`0x140ee1480` for angle.
- Direct OSS source comparison: `dentistry-implant-planner/dentistry/plan_safety.py` and `dentistry/ridge.py`; `Dental-CBCT-Viewer/src/core/safety.ts` and `src/core/measureStats.ts`; `DentCraft/crates/dentcraft-design/src/crown.rs`. The implementation uses its own clean-room vector math and projection, validates inputs more strictly, and retains no copied implementation code. The BSR-observed 2 mm safety margin and 1.25 mm observed canal radius are explicit/configurable or caller supplied; ridge thresholds are marked estimated and clinician approval required. Density/HU claims remain excluded under F06.

## Findings

### P2 — `DANGER_BREACH` label also means “below caution margin,” even without geometric penetration

At `ivn/clinical_measurements.py:575-587`, the classifier returns `DANGER_BREACH` whenever clearance is below `caution_margin_mm`, including positive clearance. The tests explicitly expect `DANGER_BREACH` at 0.999 mm clearance with a 1.5 mm hazard radius, while `penetrates_hazard` is false. This preserves the numeric margins and keeps penetration separately represented, but the band name can be read as a confirmed breach when the hazard surface is not intersected. Consider renaming the band to an unambiguous low-clearance state or documenting the distinction at the consumer boundary.

## Limits

This module is pure computation and is not a Slicer/UI integration. Verification here is synthetic and unit-level; it is not a run on `real_lower`/`real_upper`, not workstation validation, and not clinical acceptance. The archive file was confirmed present but its contents were not extracted in this audit; BSR formula review used the checked-in L3 dossier and searchable BSR knowledge records above.
