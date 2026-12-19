# Independent audit: S3-PKG-3 Windows native DLL packaging

**Audited commit:** `30eccadca81305a7e90e94d70abd91ee12849e9f`  
**Base:** `37836474`  
**Scope:** S3-PKG-3-WIN-NATIVE-DLL-PACKAGING, DoD #10  
**Audit mode:** Read-only source/test review; this report is the only file written.

## Verdict

**VERDICT: PASS (0 P0 & 0 P1).** No P0/P1 defect found in the S3-PKG-3 implementation. One P2 validation finding remains: the exact requested pytest command exits 1 due to an unrelated repo-readiness CMake inventory failure (details below). Thus the complete requested pytest command is not green.

## Scope and hygiene

- HEAD equals the requested SHA `30eccadca81305a7e90e94d70abd91ee12849e9f`.
- Exactly five owned files differ from `37836474`: `packaging/windows/README_PACKAGING.md`, `packaging/windows/build_installer.ps1`, `packaging/windows/dibix_studio.iss`, `scripts/build_windows_native_dlls.py`, and `tests/test_s3_pkg_3_win_native_dll_packaging.py`.
- No changes in `native/*.cpp`, `ivn/`, `slicer/`, or `tests/contracts/`.
- `git ls-files` contains no `.dll`, `.dylib`, `.so`, `.lib`, `.obj`, or `.pdb` artifacts.
- The builder and its S3-PKG-3 test parse with Python 3.9 AST (`feature_version=(3, 9)`); neither contains a bare `except`. No `shell=True` use was found in the builder or Windows packaging files.
- Manifest serialization has a fixed allowlisted schema, stores repository-relative source/bundle paths and SHA-256 values, and strips compiler executable/source/output paths from public compiler flags. Verification rejects unknown keys and host paths in flags. No PHI or machine/user-specific path leak was found in the `.iss` file; the fixed `C:\DIBIXData` shared-data path is intentional installer behavior.

## ABI and installed lookup parity

The builder's required exported C ABI symbols match the Python wrappers and native sources:

| Kernel | Required exports | Runtime environment variable | Wrapper's installed candidate path | Installer destination |
|---|---|---|---|---|
| `ivn_bvh` | `ivn_bvh_batch_unsigned_distance` | `IVN_BVH_LIB` | `native/ivn_bvh/ivn_bvh.dll` | `{app}\native\ivn_bvh\ivn_bvh.dll` |
| `ivn_selfint` | `ivn_selfint_detect`, `ivn_selfint_detect_subset` | `IVN_SELFINT_LIB` | `native/ivn_selfint/ivn_selfint.dll` | `{app}\native\ivn_selfint\ivn_selfint.dll` |
| `ivn_guide_vox` | `ivn_vox_sleeve_struct_size`, `ivn_vox_window_struct_size`, `ivn_vox_marching_tets`, `ivn_vox_mt_extract`, `ivn_vox_mesh_copy`, `ivn_vox_mesh_free`, `ivn_vox_eval_sleeve_csg` | `IVN_GUIDE_VOX_LIB` | `native/ivn_guide_vox/ivn_guide_vox.dll` | `{app}\native\ivn_guide_vox\ivn_guide_vox.dll` |

The wrappers also search each kernel's `native/<kernel>/build/` fallback; it is a development fallback, not a release layout discrepancy. `dibix_studio.iss` copies the staged `native` tree recursively to `{app}\native`, excluding intermediate build products. The builder verifies the required export set, x64 PE/DLL identity, static-runtime import policy, manifest hashes and source hashes, and guide-voxel ABI struct sizes (`112` and `128` bytes). The manifest verifier records extra PE exports but does not reject them; required ABI exports are enforced.

## Path, staging, and leak checks

- The Python builder rejects symlink/reparse points in the input path chain, output path chain, DLL/manifest files, and intermediate bundle path; rejects traversal, absolute, drive, backslash, control/non-ASCII, and unsafe manifest relative paths; and verifies resolved containment beneath the bundle root.
- Installer staging rejects reparse points for the manual input tree/files and native input tree/artifacts. `-NativeDllDir` and `-BuildNativeDlls` are mutually exclusive; `-RequireNativeDlls` fails closed without verified artifacts.
- Manual staging is limited to direct `docs/manual/*.md` files; the installer copies those Markdown files and installs the two relevant manual shortcuts conditionally when present.
- No PHI, host path, or user profile path is emitted in native manifest fields or embedded in `.iss` configuration. Manifest input rejects unexpected fields and validates compiler flags for host-path patterns.

## Required checks

1. Exact requested command:

   ```text
   PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts='' -q tests/test_s3_pkg_3_win_native_dll_packaging.py tests/test_s3_pkg*.py
   ```

   Result: **1 failed, 32 passed**. All `test_s3_pkg_3_win_native_dll_packaging.py` cases passed. The failure is `tests/test_s3_pkg_repo_readiness.py::test_cmake_lists_every_implantvnlib_py_file_deterministically`: it reports `ImplantVNLib/ui/ai_studio_panel.py` and `ImplantVNLib/ui/copilot_panel.py` missing from Slicer `CMakeLists.txt`. These files are outside the five S3-PKG-3 changed paths and outside this audit's implementation scope. **P2 finding:** resolve or separately disposition this repo-readiness failure before claiming the full package test glob passes.

2. `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py` — **PASS**, `0 portability violations found`.

3. `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py --strict` — **PASS**, `371 files, 0 findings (strict)`.

## Finding counts

| Severity | Count |
|---|---:|
| P0 | 0 |
| P1 | 0 |
| P2 | 1 |
| P3 | 0 |

**Verification level:** source/static audit and host-side automated checks. No Windows x64 toolchain build or Windows workstation installer execution was performed in this audit.
