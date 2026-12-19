# Independent Step 5 audit of S3-BENCH-1-BSR-BENCHMARK-KIT

## VERDICT (R2 @ `5bef6c53`): PASS

**R2 — P0: 0 | P1: 0 | P2: 2 | P3: 1** (all 6 P1, 8 P2 and 1 P3 from R1 are closed; two new P2 and one new P3 are listed in the R2 section at the end)

R1 history: FAIL @ `452fa4ef` (P0: 0 | P1: 6 | P2: 8 | P3: 1). R1 text below is kept unchanged.

---

## R1 (superseded): VERDICT: FAIL

**P0: 0 | P1: 6 | P2: 8 | P3: 1**

OpenAI Codex · codex2 · 2026-12-19 · independent cross-ecosystem review
Audited HEAD `452fa4ef587028f4e5e3fa582a58822ebdb6e70d` against `f5403e4693e4898b723b27cfae6de3f5a0f081b6`.

Six defects block acceptance. The harness can report a comparison for different datasets, derive a time from malformed CSV, miss the nearest surface, echo sensitive input on errors, replace an input file, and pass an invalid fit record. I found no hardcoded Blue Sky Plan results or clinical accuracy claim. All numbers below come from synthetic checks of the harness. No Blue Sky Plan run, sample-case comparison, physical print or clinical validation took place.

## Blocking findings

Line references without a file name refer to `scripts/benchmark_vs_bsr.py`. Each numbered item counts once.

### P1-1 · A paired result can lack a valid reference

Lines 404–418, 772–779, 824–829, 2773–2799 and 2844–2858. The protocol requires the same source CBCT and IOS (lines 21–29). I generated two valid `ivn.nav_export` plans with identical FDI 46 endpoints but different `image.volume_sha256` values (`a` repeated 64 times versus `b` repeated 64 times). The report stated “on paired dataset”, returned zero deviations and set `all_dimensions_matched=true`. Explicitly conflicting dataset IDs were also ignored. Giving both plan flags the same file succeeded. The directory resolver even prefers `nav_plan_RESEARCH_ONLY.json` to `bsr_plan.json` for the BSR role. A physical-only report retains the paired stamp despite three null comparison sections.

Reject contradictory source identifiers and accidental self-comparisons. Use role-specific, unambiguous file selection. Record whether pairing was independently established, operator-attested or unavailable. Keep synthetic and incomplete runs distinguishable from measured DoD #11 evidence. Compare source identities separately from hashes of the two exported plans, which can legitimately differ.

### P1-2 · Malformed timing CSV creates a spurious BSR duration

Lines 302–326, 1873–1875 and 1940–2008. With header `step,dibix_seconds,bsr_seconds`, the row `cad,5,"1\n2"` (an actual newline inside the quoted cell) yielded **12 seconds, 2.4×, FASTER**. No valid BSR duration of 12 was supplied. `splitlines()` drops the line boundary before CSV parsing. The default permissive reader also accepted `cad,5,"1"2` as 12 and an unterminated quote as a valid number. Short rows acquire null values and escape the extra-column check.

Read from a newline-preserving stream in strict CSV mode, verify the complete row width and reject multiline numeric fields. Add regressions for all three malformed cells and truncated records. The test at `tests/test_benchmark_vs_bsr.py:888–890` covers only extra columns.

### P1-3 · Fixed KDTree candidate counts miss the true nearest triangle

Lines 1235–1242, 1267–1294, 1320–1352 and 1730–1778. At the default 0.20 mm spacing, compare a 0.12 mm cube with top centered at the origin plus a separate closed regular 24-sided prism of radius 0.08 mm from z = 0.02 to 0.10 mm. Fan-triangulate each prism cap from its center. In just one copy, split the cube lid into four triangles at its center. Leave the other lid as two triangles on a diagonal. Both surfaces are identical, closed and free of self-intersections.

The origin lies on the reference lid, so its distance and the symmetric Hausdorff distance are **0 mm**. Both returned **0.020 mm**. All 16 nearest sample entries came from the prism cap, whose center is repeated for each face. The reference lid's nearest centroid is about 0.02828 mm away. No scale band separates those faces. An independent single-solid check on a regular 64-sided prism (radius 8 mm, height 2 mm, one cap fan center moved 0.04 mm along x within its plane) returned **0.01155608 mm** instead of zero. Both meshes had the same volume and zero self-intersections.

The point-to-triangle projection only sees the selected faces. Use a search with a geometric lower bound for every excluded face, such as triangle bounding boxes and branch-and-bound. Compare against exhaustive projection on small meshes with different triangulations. Increasing a fixed neighbor count leaves the same failure possible.

### P1-4 · Error output can disclose raw identifiers and paths

Lines 224–243 and 2906–2948. An invalid 11-digit synthetic integer in JSON `fdi` was printed verbatim to stderr by `main` on exit 2. The same digits passed as a string were blocked without echo. The numeric branch interpolates the rejected value. Separately, an invalid path-shaped value for `--sample-spacing-mm` or a misspelled output flag printed the full synthetic path through argparse before the guarded block.

Use fixed, value-free diagnostics for rejected FDI values and parser failures. Capture both output streams and assert absence of the original canaries for each failure mode. No patient data was used.

### P1-5 · A report can replace a source artifact

Lines 365–382 and 2929–2941. A simulated CLI invocation using a plan path as `--out-json` returned 0 and submitted that input path to `os.replace`. Only the two output destinations are compared. This can destroy the reference file whose digest the report records.

Resolve all selected inputs, including the files chosen inside export directories, before validating either destination. Reject input/output aliases and preserve the original bytes. Test this for both report formats. The audit intercepted filesystem writes in memory.

### P1-6 · Invalid bore measurements can pass the included DoD #12 check

Lines 2366–2390 and 2439–2474. With passing seating, rocking, inspection and retention checks and ovality 0.01 mm, a direct error of 0.1000 mm plus nominal 5.0000 and measured 5.1009 mm returned `PASS`. The measured difference is 0.1009 mm, above the configured 0.1000 mm limit. The consistency tolerance lets the direct figure override it. A measured diameter of −1 with a direct error of 0.10 and no nominal diameter also passed.

Validate every supplied diameter as positive. When both representations are available, prevent a passing summary if either exceeds the configured limit. Reject incomplete or contradictory supplemental measurements. These results concern software behavior under the kit's defaults only.

## Other findings

| ID | Location | Evidence and recommended correction |
|---|---|---|
| P2-1 | 365–396, 2929–2948 | Each individual write uses a neighboring temporary file, flush, fsync and replace. Injecting `OSError` on the Markdown replace returned 2 after JSON had been published. Preflight cannot provide the promised all-or-nothing pair. Stage both and publish one versioned bundle or provide rollback and explicit recovery semantics. |
| P2-2 | 250–273, 750–757, 1028–1053, 1865–1878, 2066–2078, 2827–2837 | Inputs follow symlinks and are reopened after hashing. Simulating a changed timing file produced the old digest with the new ratio. Timing and physical files are even hashed twice. Enforce the requested link policy on input leaves and ancestors and hash the same snapshot that is parsed. |
| P2-3 | 781–805 | With a single `implant` wrapper, top-level `fdi=36`, `site_fdi=46` and inner `fdi=46`, the loader silently selected 46. Simultaneous conflicting `implants` and `implant` containers also silently selected the list. Reject contradictory identifiers and ambiguous layouts before matching. |
| P2-4 | 621–650, 899–920, protocol line 55 | Two 10 mm endpoint spans with explicit catalog lengths 10.004 and 10.000 mm produced `length_match=true` and zero delta despite the 0.001 mm comparison tolerance. Equal declared lengths with a 0.004 mm span difference produced a mismatch. Preserve nominal and derived lengths separately and use the nominal pair for the catalog check. |
| P2-5 | 840–888 | The public pose API trusts any `sites_by_fdi` mapping. Reversing a unit axis in a previously loaded site while keeping its endpoints identical produced zero entry and apex deviations with a 180° angle. Revalidate normalized sites on entry or keep this representation private. The normal file loader does check axis consistency. |
| P2-6 | 15–17, 513–518, 772–776, 1913–1976, protocol line 29 | Extra timing columns and nested plan metadata containing synthetic DICOM or F06 markers were accepted. They were dropped from the report, so this is an intake coverage gap. Validate all fields recursively with narrow exceptions for legitimate digests, or reject unknown fields. |
| P2-7 | 1921–1934, 2702–2707 | Timing step names containing pipes and backticks passed the guard. The Markdown row acquired extra cells before the true timing and outcome, while JSON stayed correct. Escape table delimiters and code spans or use a restricted step identifier. |
| P2-8 | 1204–1248, 1377–1409, 1727–1778, 2657 | The maximum is over source centroids and original vertices. A 0.12 × 0.12 × 0.012 mm closed slab versus the same slab with a centered 0.030 mm square through-hole gave **0.004 mm**. The center of the intact lid is 0.015 mm from the hole rim, and the reverse wall distance is at most 0.006 mm. Thus the exact symmetric maximum is **0.015 mm**. Querying the center directly returned 0.015 mm. This separate sampling limitation remains even with exact nearest-face lookup. Retain `ESTIMATED`, label the sampled maximum explicitly and provide an error bound or adaptive refinement if exactness is required. |
| P3-1 | 1196–1204, 1248, 1842–1846 | The reported effective spacing omits the 256 subdivision cap. For a right triangle with 60 and 0.2 mm legs, the reportable spacing was 0.20 mm while the longest subedge was 0.234376 mm. Report actual maximum subedge length and whether clipping occurred. |

## Verification record

- The checkout was clean and detached at the requested SHA. Commits `971f02f2`, `f5bb99b7` and `452fa4ef` changed only `scripts/benchmark_vs_bsr.py`, `tests/test_benchmark_vs_bsr.py` and `docs/qa/BSR_BENCHMARK_AND_3DPRINT_PROTOCOL.md`. The contract diff was empty. `git diff --check f5403e46..HEAD` exited 0.
- The diff contains three text files. Inspection found no BSR binary, raw pseudocode, GPL source or new runtime dependency. The protocol's observed preset references are separate from benchmark results. Protocol lines 127–143 explicitly mark sample tables as illustrative.
- Both Python files parsed with `feature_version=(3, 9)` and compiled in memory under CPython 3.9.6. Both had zero bare handlers and zero silent pass-only handlers. Tests ran serially under CPython 3.14.6, NumPy 2.5.5 and SciPy 1.18.1. The shared environment resolved `ivn.__file__` to `AUDIT-S3-BENCH-1/ivn/__init__.py` inside this worktree.

```text
python -m pytest -o addopts='' -q tests/test_benchmark_vs_bsr.py
..................                                                       [100%]
18 passed in 5.56s
python scripts/check_portability.py scripts/benchmark_vs_bsr.py tests/test_benchmark_vs_bsr.py
OK: 0 portability violations found.
python scripts/check_portability.py
OK: 0 portability violations found.
```

- In 256 seeded pose comparisons (NumPy seed 452, half of the first plans in RAS), independent Euclidean distances, cross-product lateral distance, signed projection on the BSR axis and half-angle checks agreed within 4.27 × 10⁻¹⁴ mm and 2.85 × 10⁻¹⁴ degrees. The tests also cover reflection rejection and null metrics for disjoint FDI sets.
- Empty requests, unpaired plan or mesh flags, empty timing rows, mismatched step sets and missing, blank, zero, negative, nonfinite or Boolean BSR durations were rejected. Without timing input the timing section was null. Valid slower steps remained visible. The protocol's illustrative CSV retained both slowdowns.
- Standard output symlink rejection and equal-output rejection passed the provided tests. In-memory probes confirmed rejection of a symlink parent and exercised a second-file replacement failure without changing source files. Recognized timing fields rejected synthetic DICOM, F06 and path canaries without echo. The exceptions above are reproducible outside those covered paths.
- This report is the only worktree addition. No source or test edits, acceptance changes, commit or approval were made.

---

## R2 — Independent Step 5 re-audit @ `5bef6c53`

Claude Opus 5.5 High · max5x · 2026-12-19 · cross-ecosystem re-audit of the R1 Codex findings. Read-only on source and tests. The only change is to this report. Nothing was committed.

### R2 VERDICT: PASS — P0: 0 | P1: 0 | P2: 2 | P3: 1

All 15 R1 findings are closed. I re-ran each Codex counterexample independently with my own probe scripts, kept outside the repo in `/tmp/s3b_r2/`. Two new P2 residuals and one P3 remain. Neither P2 blocks acceptance, but both should be fixed before real DoD #11 data is collected. Every result is synthetic harness behaviour. No Blue Sky Plan run, real-case comparison, physical print or clinical validation took place.

### Gate checks

- `git rev-parse HEAD` = `5bef6c53a3b8229764fb0bd5c7b3b5438260e924`. The tree is clean apart from this untracked report.
- Scope: `git diff --stat f5403e46..HEAD` and `452fa4ef..HEAD` touch only `scripts/benchmark_vs_bsr.py`, `tests/test_benchmark_vs_bsr.py` and `docs/qa/BSR_BENCHMARK_AND_3DPRINT_PROTOCOL.md`. The diff under `tests/contracts/` is empty. `git diff --check f5403e46..HEAD` exits 0.
- Python 3.9 compatibility: both files parse with `ast.parse(feature_version=(3, 9))` and compile under CPython 3.9.6 (`/usr/bin/python3`). Both use `from __future__ import annotations`. There are 0 bare `except` clauses and 0 pass-only handlers. The two `except BaseException` handlers (lines 468 and 523) clean up and then re-raise, which is acceptable.
- Tests, run serially without `-n`: the requested glob `tests/test_s3_bench_1*.py` matches no file. This WP's suite is `tests/test_benchmark_vs_bsr.py`.

```text
PYTHONPATH=…/implant:…/slicer/ImplantVN:…/scripts .venv/bin/pytest -o addopts='' -q tests/test_benchmark_vs_bsr.py
27 passed in 18.54s          (CPython 3.14.6; ivn resolved to this worktree)
.venv/bin/python scripts/check_portability.py                                   -> OK: 0 portability violations found.
.venv/bin/python scripts/check_portability.py scripts/benchmark_vs_bsr.py tests/test_benchmark_vs_bsr.py -> OK: 0
```

- No fabricated BSR numbers: the protocol diff `452fa4ef..HEAD` only changes method and provenance wording. The script has no hardcoded BSR results. The only clock read is `generated_utc`. Every timing value comes from operator input.

### Closure of the R1 findings (independent re-run)

| R1 ID | R2 result | Evidence |
|---|---|---|
| P1-1 | **CLOSED** | Plans with different `image.volume_sha256` (`a`×64 vs `b`×64) are rejected, including under `operator_attested`. Conflicting `dataset_id`, `case_id`, `ios_sha256`, `shape_ijk`, spacing, origin and direction are rejected. The same path and a hardlinked path are rejected (`_paths_alias` with `samefile`). Directory resolution is role-specific: the BSR role never picks `nav_plan_RESEARCH_ONLY.json`, and an ambiguous directory fails. A physical-only run gives `PHYSICAL_ONLY_INCOMPLETE` with no "paired dataset" stamp. Synthetic, unpaired and operator-attested runs each get their own `evidence_status` and disclaimer. Residual: see N-1. |
| P1-2 | **CLOSED** | `cad,5,"1\n2"`, `"1\r2"`, `"1"2`, an unterminated quote and a short row are each rejected (strict `csv.reader` on `StringIO(newline="")`, row-width check, multiline-cell check). Multiline numeric strings are also rejected on the JSON path. CRLF still parses. Residual of a different kind: see N-2. |
| P1-3 | **CLOSED** | Codex case 1 (cube with a 2-triangle lid vs a 4-triangle lid, plus a 24-sided prism) gives Hausdorff `6.9e-18` mm. Case 2 (64-sided prism, cap fan centre moved 0.04 mm) gives `5.4e-14` mm. Both were 0.020 and 0.0116 mm in R1. Independent brute force: 25 random triangle soups (5–300 triangles, scales 0.01–30 mm) × 450 query points, including points within about 1 µm of vertices. The maximum `|BVH − exhaustive|` is `8.9e-16` mm. I read the AABB lower-bound pruning (`d_box <= best + 1e-12·scale`) and it is correct. |
| P1-4 | **CLOSED** | I sent canaries (an 11-digit FDI as int, float, negative and string; canary JSON keys and values; host paths in nested metadata; canary CSV headers, cells, steps and sample IDs; invalid UTF-8; and bad CLI values for `--sample-spacing-mm`, `--out-jsn=`, `--pairing-attestation`, `--max-bore-id-error-mm`, a positional path and `--case-label`). All 25 cases returned exit 2 and nothing leaked on stdout or stderr. `_ZeroEchoArgumentParser.error` prints only a fixed message. |
| P1-5 | **CLOSED** | `--out-json` and `--out-md` were each pointed at: the plan JSON resolved inside an export directory, the STL resolved inside an export directory, a hardlink to the timings CSV, a different-case alias on case-insensitive APFS, a `x/../` path, and a directory. All returned 2, and every input kept its original bytes. A fresh output inside the export directory is still allowed. |
| P1-6 | **CLOSED** | Direct error 0.1000 with 5.0000 → 5.1009 now gives `FAIL BORE_ID_ERROR_EXCEEDED` with a reported 0.1009. Measured −1, nominal −5.05, nominal-only and measured-only each give `MISSING_REQUIRED_MEASUREMENT`. A sign-contradicting direct error (−0.05 vs +0.05) raises an error. |
| P2-1 | **CLOSED** | Both outputs existed beforehand, and the second `os.replace` fails: rc=2, the old JSON is restored, the old MD is untouched and no `.bench_*` temp file is left. |
| P2-2 | **CLOSED** | A symlinked leaf, a symlinked export directory and a symlinked parent directory are each rejected for STL, plan and timings (`O_NOFOLLOW` + ancestor walk). Each input file is `os.open`ed exactly once in a full run, and the hash and the parse use that same snapshot. |
| P2-3 | **CLOSED** | Top-level `fdi=36` / `site_fdi=46` with an inner `fdi=46` is rejected, as is an `implants` list alongside an `implant` wrapper and a site with conflicting `fdi`/`site_fdi`. |
| P2-4 | **CLOSED** | Catalog lengths 10.004 vs 10.000 give `length_match=false` with Δ 0.004 (`length_match_basis="catalog_nominal"`). Equal catalog lengths with a 0.004 mm span difference match, and `geometric_length_delta_mm=0.004` is reported separately. |
| P2-5 | **CLOSED** | `compare_implant_poses` now revalidates every `sites_by_fdi` entry. A reversed axis is rejected (`inconsistent with (apex - entry)`), as is a non-unit axis. A re-keyed FDI matches nothing (fails closed; no numbers produced). |
| P2-6 | **CLOSED** | Extra CSV and JSON columns, keys, and nested plan metadata are screened recursively by `ivn.phi_f06_guard` (DICOM tag, HU/F06, long digit run, host path), and the messages carry no values. |
| P2-7 | **CLOSED** | Step names containing `|`, `` ` ``, `<` or `>` are rejected at intake. `_md_code_cell` escapes pipes and backtick fences. |
| P2-8 | **CLOSED (disclosure)** | The Codex slab still has a sampled maximum of 0.004 mm, as expected. The report now flags `hausdorff_is_sampled_lower_bound=true`, gives `hausdorff_sampling_error_bound_mm=0.1131` and `hausdorff_exact_upper_bound_mm=0.1171` (≥ the true 0.015), and the MD label reads "Hausdorff Max (sampled, ESTIMATED)". I checked the bound: the queries are subtriangle centroids; distance-to-surface is 1-Lipschitz; and every point of a subtriangle lies within 2/3 of a median, which is ≤ 2/3 of the longest subedge, of its centroid. So the upper bound is rigorous. For a box shifted 0.5 mm the reported maximum is 0.5000 with an upper bound of 0.633. |
| P3-1 | **CLOSED** | A 60 × 0.2 mm right triangle reports `subdivision_cap=256`, `*_subdivision_capped=true` and `actual_max_subedge_mm=0.234376` (equal to hypot(60, 0.2)/256). |

### New R2 findings

| ID | Sev | Location | Evidence and recommended correction |
|---|---|---|---|
| N-1 | P2 | `_run_benchmark_with_sources` ~3890–3935; `render_markdown_report` | **Byte-identical copies still count as measured DoD #11 evidence.** Same-path and hardlink self-comparison are now rejected. A *copy* of the DIBIX plan and STL passed as the BSR inputs, with valid matching CBCT and IOS digests, gives `pairing_status=INDEPENDENTLY_VERIFIED`, `dod11_complete=true`, `evidence_status=DOD11_MEASURED_PAIRED`, the "Head-to-head … on paired dataset" stamp and zero deviations. The only signal is `plan_file_digests_identical=true` / `stl_file_digests_identical=true` in the JSON. The Markdown summary does not show it. Two exports from different planning systems cannot legitimately be byte-identical. Fix: when either flag is true, set `dod11_complete=false` with a distinct `evidence_status` such as `SELF_COMPARISON_SUSPECTED` (or reject outright), and show the flags in the Markdown. I graded this P2 because the R1 counterexamples (different datasets, same file, directory preference) are closed and the condition is recorded in the JSON. The Lead may escalate it if DoD #11 acceptance relies on `dod11_complete` alone. |
| N-2 | P2 | `_finite_float` lines 208–240 | **Python's `float()` grammar accepts `_` digit separators.** A timing CSV cell `cad,5,1_2` and a JSON string `"1_2"` both yield `bsr_seconds=12.0`. That is the same spurious-12-second symptom as R1 P1-2, through a different malformed cell. On the physical log, `bore_id_error_mm="0_05"` is read as 5.0 mm. Non-ASCII digits are already rejected by the guard. Fix: match numeric strings against a strict decimal regex (for example `\A[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?\Z`) before calling `float()`, and add a regression test. |
| N-3 | P3 | line ~2238 | `assert best is not None` sits on the production path and is stripped under `python -O`. It cannot fail with the current control flow. Replace it with an explicit check for hygiene. |

### R2 verification record

- Probes: `/tmp/s3b_r2/probe1.py` (pairing, CSV numerics, stamps), `probe_bvh.py` (exhaustive vs BVH), `probe_echo.py` (25 canary and argparse cases) and `probe3.py` (bore, clobber, rollback, symlink, single snapshot, sites revalidation, the Codex meshes, slab bound, P3-1). The probes used only synthetic data and no patient data. The probes imported the test-file mesh builders (`_make_cube_with_split_lid`, `_make_closed_prism`, `_combine_meshes`, `_make_closed_box`) for geometry. The checks and brute-force reference are my own.
- Validation level: synthetic harness only. No `PythonSlicer` run on `real_lower`/`real_upper`, no Windows run, no Blue Sky Plan run and no physical print. This WP is a benchmark and verification kit, so DoD #11/#12 evidence still requires a real paired case and a real print, each with a named operator, date and workstation.
- No source, test or contract edits, no commit and no approval were made by this audit.
