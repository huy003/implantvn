VERDICT: FAIL
Audited Commit SHA: a4b1b048
Main Base SHA: 928757dd
Finding Counts: P0: 1 | P1: 2 | P2: 0 | P3: 0

# AUDIT-V2171R3 · V2-171 R4

**Withhold sign-off.** Both runtimes reproduced the following results. Counts group related counterexamples by R2 finding.

## Open

- **P0-1 · Identifiers still persist** (`ivn/phi_f06_guard.py:308–312,607–624,672–682`). The single-token pattern and separate word checks miss partially joined names. Synthetic `nguyengia_a`, `01nguyenquynh_a`, `nguyen_vana` and `01nguyennhunga` passed as EKB case references and follow-up notes, unlock notes and mesh part IDs. The ledger verified. As `implant_id`, each appeared verbatim in the exported plan, XNav JSON and tar. Standalone QC returned `PASS, phi_free=True` and disk verification passed. Mixed-accent `nguyễnnhunga` also passed as a note. Restrict IDs to issued pseudonyms and apply the same name vocabulary across partial and full joins.
- **P1-1 · A version edit restores the shifted canal** (`ivn/seg_runner.py:2036–2055,2308–2321`). With the actual `21b72d55` runner and injected NIfTI parser, a 6×6×8 five-label fixture with 24 canal voxels and offset 348 produced 48 differing canal voxels. Correcting the header to 352 and changing only the stale metadata's `schema_version` to `seg_runner.v2` yielded `from_cache=True`, zero runner calls and **48 differences**. No NPZ or digest edits. Bind the decoder revision to the cache key and stored data, keeping legacy demo loading explicit.
- **P1-4 · Approval prose and required-field checks still diverge** (`ivn/xnav_case_export.py:144–198,420–430,838–856,1788–1796`). `Clinical approval granted` and `Surgical approval granted` passed preset validation. The per-value `source` was discarded, but top-level `preset_source` carried either claim into JSON and tar, even as a nested `{"label":"RESEARCH ONLY - Clinical approval granted"}`. Both verifiers passed. An `ESTIMATED - Clinical approval granted` assumption passed pre-write validation, standalone QC and disk verification after deterministic repacking. Pin emitted and accepted text and constrain provenance fields.
  - Injecting a single deletion immediately before the exporter's final payload checks still wrote a package without `image_position_mm`, `frame_status` or `navident_research.label` in separate trials. Standalone QC returned `PASS, schema_passed=True` for each. Disk verification rejected all three. A missing root `label` allowed writing but failed both verifiers. Use one full-package schema at all three boundaries.

## Passing controls

- **P0-1** blocked all ten requested strings with no identifier echo in exceptions or causes, plus mixed accents and multi-caret PN. All seven technical labels, `đường dẫn mẫu` and `bo sung do luong the tich ghep` passed.
- **P1-1** rejected 348 on R4. With untouched v1 metadata, 352 recomputed (`from_cache=False`, `seg_runner.v2`, zero differences), then hit with zero differences. Unknown v999, altered input/series hashes and review status were rejected. V2 also rejected altered NPZ/raw hashes, model and shape. List/dict versions stopped before inference with `TypeError` instead of `SegmentationError`.
- **P1-4** blocked `APPROVED FOR SURGERY`, `CLINICALLY APPROVED` and mixed-case variants. Clean custom per-value source prose was absent from the package. The loader emitted exactly `IMAGE_POSITION_ASSUMPTION_TEXT`. All three gates rejected missing approval, assumption, confirmation, round-trip label/status/passed and Navident unit.
- **P2-1 closed** (`ivn/knowledge/store.py:228–278,572–630`). Observed `O_NOFOLLOW`. A different inode substituted immediately after open was rejected by the descriptor/path checks. A symlink swap after reading preserved the original relative path and SHA-256 in a verified two-event ledger. The replacement-only reviewer was denied. No post-read `p.resolve()`.
- **P2-2 closed** (`ivn/xnav_case_export.py:1687–1692`). All 48 combinations passed at root and nested `created_utc` under both PHI settings. Invalid leap day, +01:00, naive time, bool, integer, float, list and dict were rejected. Null, leap-day Z, +00:00 and fractional Z passed.

## Verification

- Reviewed `4924fdba..a4b1b048` on `team/AUDIT-V2171` (four source files, one regression file and the DONE note). The R2 report names `faefe988`. Its child `4924fdba` added only that report. Empty `main...HEAD` contract diff, clean merge-tree `d0c881fb26f1f1a5721071a9fefd2dfe44b4a2cb` and clean `git diff --check main...HEAD`.
- Guarded pytest (`test_v2_171*`, `test_seg_runner`, `test_v2_105*`, `test_v2_101*`) **606 passed in 13.24s**. Portability 0 violations, Windows readiness 0 findings (276 files), WP gate `V2-171-P0-EKB-XNAV-CORE --base main` OK. Python 3.9 AST passed all 5 R4 and 17 branch Python files.
- macOS shared Python 3.14.6 and headless PythonSlicer 3.9.10 both imported `AUDIT-V2171/ivn/__init__.py` with `PYTHONPATH=$PWD:$PWD/slicer/ImplantVN`, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8` and `PYTHONUTF8=1`. On local `real_lower` and `real_upper`, both runtimes loaded five `draft_ai` masks per bundle via `real_segmentation.load_segmentation` and passed `slicer_nav_export_check.py` with simulated poses and 20 negative checks per bundle. No Windows workstation or clinical validation.
