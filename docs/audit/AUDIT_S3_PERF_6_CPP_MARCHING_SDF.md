# S3-PERF-6 Independent C++ Marching SDF Audit

**Audited commit:** `a0d62dfd234303acbb43e4aac4691c0d74c582ab`  
**Audit scope:** the four S3-PERF-6 files relative to `main`; native C++17 marching tetrahedra and multi-sleeve CSG; Python ctypes wrapper and builder; targeted tests. Source and tests were read-only. This report is the only file added by the audit.

## Verdict

**VERDICT: PASS (0 P0 & 0 P1)**  
Finding counts: **P0 0 · P1 0 · P2 1 · P3 0**.

The audit host was macOS arm64 with Python 3.14.6. No clinical or Windows runtime qualification is implied.

## Commit and scope checks

| Check | Result |
|---|---|
| `HEAD` exact SHA | PASS — matches the audited SHA above |
| Changed files from merge-base with `main` | PASS — exactly four additions: `ivn/_guide_vox_native.py`, `native/ivn_guide_vox/build_guide_vox.py`, `native/ivn_guide_vox/ivn_guide_vox.cpp`, `tests/test_s3_perf_6_guide_vox_native.py` |
| Tracked binaries | PASS — no `.dylib`, `.dll`, `.so`, object, archive, or bytecode artifacts tracked |
| `tests/contracts/*` edits | PASS — none |
| Python 3.9 AST | PASS — target wrapper and build script parse with `feature_version=(3, 9)` in the targeted test |
| Bare Python `except:` | PASS — none in the target Python files |
| Clean diff whitespace | PASS — `git diff --check $(git merge-base HEAD main)..HEAD` |

## Geometry and native safety evidence

The targeted suite checks closed surfaces using undirected edge incidence, directed-edge duplication, pinches, degenerate faces, connected components, signed volume, and Euler characteristic per connected component. The tested examples include analytic sphere/box/cylinder surfaces, a hollow shell, a genus-1 torus, all 16 tetrahedron masks, disjoint components, exact-zero grid ties, and a 4×4×4 checkerboard field. Expected Euler values include sphere `2`, torus `0`, hollow shell `4`, and checkerboard `−44`; all tested edges are closed and 2-manifold, winding has positive signed volume, and the reported genus relation is `χ = 2 − 2g` per closed connected orientable component. Self-intersection checks also pass for the checkerboard and hollow shell.

Extreme-scale and error-path coverage includes SDF values near `1e200`, grid spacing at `1e200` and `1e−200`, overflowed grid endpoints, non-finite values, boundary-touch rejection when padding is disabled, and padded `1×1×1` extraction. The native code checks finite values before in-place CSG mutation, rescales norm/projection work to avoid squared-magnitude overflow/underflow, and returns fail-closed status codes for invalid ranges and capacity. CSG output hashes are asserted identical at thread counts 1, 2, 4, and 8; a native aliasing case also compares a parallel run bit-for-bit against the non-aliased serial reference.

The ASan+UBSan driver exercises both extraction ABIs, cleanup through `ivn_vox_mesh_free`, CSG in float32/float64, error paths, extreme magnitudes, and aliasing. Ownership uses RAII `std::vector` buffers plus a paired opaque-handle `new`/`delete`; no C allocator calls appear in the native implementation. The driver completed without sanitizer findings. No standalone leak-sanitizer mode was separately enabled, so the leak conclusion combines exercised handle lifecycle, RAII review, and sanitizer run.

The builder and loader reject symlink paths using `lstat`; the Windows-specific reparse-point attribute branch is present in both paths. The Linux/macOS build uses strict warnings as errors and the exported code uses only the standard library. Python target files import only stdlib plus `ctypes`/`numpy` at runtime; the builder has no external build dependency. The algorithm is independently expressed as a Kuhn six-tetrahedron decomposition, canonical lattice-edge deduplication, interpolated iso-crossings, and analytic sleeve/window SDF composition. BSR notes identify BlueSky's guide-volume marching-cubes/FlyingEdges path (`/Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md`, `/Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_D_bspcad_L3.md`); the audit found no copied pseudocode or third-party implementation in the four files. A relevant OSS source review (`/Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-mesh/src/lib.rs` and `src/bvh.rs`) showed indexed `f64` mesh topology and BVH utilities, not a competing SDF extractor used by this implementation.

## Commands and results

`python` is not on this audit shell's PATH, so the requested pytest command was run equivalently with the available `python3` executable:

```text
python3 -m pytest -o addopts='' -q tests/test_s3_perf_6_guide_vox_native.py
15 passed, 1 warning in 102.80s
```

The warning is an upstream `anyio` pytest deprecation notice (`CallSpec2` rename), unrelated to this change. The suite was run without xdist.

```text
python3 scripts/check_portability.py
OK: 0 portability violations found.
```

## Findings

### P2 — Windows native build and reparse-point behavior not exercised on this host

The audit host cannot execute the Windows/MSVC or MinGW builder branch, nor the Windows reparse-point rejection test path. Static review confirms explicit Windows compiler selection, Windows DLL naming, and `FILE_ATTRIBUTE_REPARSE_POINT` checks, while macOS symlink tests pass. Run the targeted test on Windows before claiming Windows runtime qualification. This platform validation gap does not block the requested P0/P1 audit verdict.
