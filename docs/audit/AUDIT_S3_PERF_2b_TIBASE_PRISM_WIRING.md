# S3-PERF-2b Ti-base Prism Wiring Audit

- **Audited revision:** `3207b62338402b9074c24f36c75d7b3dbd90866a`
- **Comparison base:** `main` merge-base `95853c4bad34f4a84014dc9f30d85e0f9201d2f9`
- **Audit type:** independent, read-only source/test audit; this report is the only file written.
- **Verification level:** targeted synthetic pytest suite and static portability checks. No `PythonSlicer` run on `real_lower`/`real_upper`, Windows workstation run, or clinical validation was performed.

## Scope and hygiene

The checkout was exactly at the requested SHA before the audit. Against the comparison base, the candidate changes only `slicer/ImplantVN/ImplantVNLib/logic/prosthetic_step.py` and adds `tests/test_s3_perf_2b_tibase_prism_wiring.py`. There are zero changed paths under `tests/contracts/`. `git diff --check` is clean.

Both scoped Python files parse with `ast.parse(..., feature_version=(3, 9))`; neither contains a bare `except:` or `except: pass`. The dedicated test also exercises those AST checks.

## Geometry, provenance, and QC review

- Draft input generation uses `cylinder_mesh(..., sides=100)` and returns the existing two-tuple interface. Only the exact draft arrays are associated with a `DraftTiBasePrism` token. Registry callbacks now evict on collection of either array and capture their lock/registry references for interpreter-shutdown safety.
- The call path forwards the token only for `CBCT_LPS`; it snapshots token-tagged arrays, marks the snapshots read-only, and revalidates the copied arrays before screw-channel sizing. The downstream analytic path independently regenerates the cylinder and requires bit-identical vertices and faces before using it. Thus a mutation during/after lookup cannot authorize analytic geometry unless the immutable snapshot still matches the token.
- The analytic cross-section distance is the Euclidean signed distance to the regular 100-gon: it uses the polygon apothem, side-normal phase, and vertex distance outside each edge segment. The prism SDF combines that 2D distance with the axial slab using the standard capped-prism SDF. The aligned shortcut represents the same clipped/extruded polygonal prism; the tilted path retains the exact mesh distance path where needed. This is polygonal-cylinder parity, not circular-cylinder approximation.
- The fast path changes only how the Ti-base/chimney SDF is evaluated. Its union/difference, cement-gap, minimum-wall, and screw-channel operations and thresholds remain in the existing `build_crown_on_tibase` path. I found no changed decision threshold or fail-open fallback. If provenance, frame, geometry, or alignment checks fail, it falls back to the existing exact mesh SDF; invalid inputs continue to raise through existing validation.
- Dedicated tests compare signed distances against the exact mesh reference on aligned and tilted poses, assert end-to-end volume/wall/channel parity, and reject copied, sliced, mutated, face-swapped, mixed, imported, cross-frame, subclassed, and forged-token inputs from `analytic_prism`. They also cover weakref eviction, concurrent use, shutdown safety, and TOCTOU mutation.

## Commands and results

```text
PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts='' -q tests/test_s3_perf_2b*.py tests/test_s3_perf_2*.py
24 passed, 1 skipped in 119.59s
```

The skip is `test_r2_5_vtk_band_max_edge_05_parity_on_arbitrary_tibase`, guarded by `vtk_available()` because it requires VTK from the PythonSlicer runtime. The requested run used the specified interpreter and did not use parallel pytest.

```text
/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py
OK: 0 portability violations found.

/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py --strict
Windows readiness: 347 files, 0 findings (strict)
```

## Findings and verdict

No P0, P1, P2, or P3 source/test defects were found in the audited revision. Runtime evidence is synthetic/static only; real-case Slicer verification and clinical validation remain unclaimed.

**VERDICT: PASS (0 P0 & 0 P1)** — targeted code, parity, fallback, hygiene, portability, and Windows-readiness checks pass at the audited SHA.
