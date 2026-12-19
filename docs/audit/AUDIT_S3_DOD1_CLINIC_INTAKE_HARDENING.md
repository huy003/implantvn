# Independent audit — S3-DOD1 clinic intake hardening

| Field | Value |
|---|---|
| Audited SHA | `dbe39142eb8aaf1215042ce09208eba0e2092963` |
| Auditor | OpenAI Codex (`codex1`), independent cross-ecosystem Step 5 |
| Date | 2026-12-19 |
| Scope | `ivn/clinic_intake_hardening.py`, `tests/test_s3_dod1_clinic_intake_hardening.py` |

**VERDICT: PASS** (0 P0, 0 P1)

**P0: 0 | P1: 0 | P2: 1 | P3: 0**

Verification level: clean-room synthetic fixtures, specified pytest run, static source review, Python 3.9 AST parse, and portability scan. No patient or BlueSky sample data was read. No Slicer/real-case run or clinical sign-off was performed.

## 1. Commit and scope

- `git rev-parse HEAD` equals the requested SHA. The worktree was clean before this report was created.
- The commit diff contains exactly the two scoped paths and zero changes under `tests/contracts/*`.
- Both paths already exist in the parent commit: Git reports `M`, not `A`. See P2-1; the actual changed-path scope is still exactly two files.
- Both source and test parse with `ast.parse(..., feature_version=(3, 9))`. No bare `except:` handler was found.
- Tests use in-memory/synthetic DICOM headers and meshes, temporary files, and mocked reparse-point metadata. No external case bundle or network use is in the test path.

## 2. Requirement review

- **PHI, UID and path error echo:** header fields are constrained to closed dataclass fields and checked for PHI keys/values, raw dotted UIDs, path delimiters and suspicious Unicode before acceptance (`ivn/clinic_intake_hardening.py:520-710, 880-928`). DICOM UID is hashed before report storage (`:932-942`). File-read errors use fixed messages and do not include path strings (`:1218-1327`). Synthetic adversarial tests assert no echo for forbidden header values, raw UIDs, symlinks and missing files (`tests/test_s3_dod1_clinic_intake_hardening.py:444-544, 599-680, 881-976, 1056-1100`).
- **Symlink/reparse and race checks:** ancestor components and final entries are checked without following links (`:1143-1182`); POSIX opens each component using `dir_fd`/`O_NOFOLLOW`, then verifies the opened file identity against `lstat` (`:1185-1228, 1278-1315`). The non-POSIX path also rejects reparse metadata and verifies the opened file identity. Synthetic tests cover file/parent symlinks, simulated reparse attributes and path-safe failures.
- **F06 lock:** all reports enforce uncalibrated grayscale, `hu_calibrated=False`, quantitative HU blocked, and phantom verification required (`:1420-1458, 2048-2074`). Dental CBCT vendor/model matches and non-CT modalities are locked; medical CT is only a candidate, with conservative downgrade on mixed or missing rescale metadata (`:1945-2037`). Tests cover vendor/model signatures, homoglyphs, mixed series and non-CT modality (`:364-443, 1184-1280`).
- **DICOM edge cases:** geometry sorts by projected physical position, rejects excessive tilt/shear and spacing gaps, reports variable thickness, verifies matrix/pixel/orientation consistency, and handles per-slice rescale and multi-series selection (`:944-1150, 1756-2045`). Multi-frame and unsupported pixel formats fail closed (`:1024-1080`). Tests cover gantry tilt, uneven spacing, RescaleSlope/Intercept, RescaleType, MONOCHROME1/lossy formats, variable thickness and explicit multi-series selection (`:218-363, 1282-1423`).
- **IOS units and topology:** repair does not mutate caller arrays; extreme scale is rejected using mm-scale bounds (`:2374-2575`). Closed negative-volume manifold meshes are flipped and revalidated; open boundaries and non-manifold edges/vertices produce warnings and cannot earn `PASS`; failed/skipped self-intersection checks remain `None`, not zero (`:2580-2695`). Tests cover millimeter-scale acceptance, extreme scales, open meshes, inverted winding, non-manifold edges, pinch vertices, split arches, welding and self-intersections (`:682-880, 1102-1183, 1424-1447`).

## 3. Commands

```text
PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts='' -q tests/test_s3_dod1_clinic_intake_hardening.py
72 passed in 2.90s

/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py
OK: 0 portability violations found.
```

## 4. Findings

### P2-1 — Commit changes two existing paths; they are not new files

The task description calls these “2 new files,” but `git ls-tree dbe39142^` contains both paths and `git diff-tree` marks both as modified. This does not expand the changed-path scope or affect runtime behavior, but the audit record should describe this commit as editing two existing files. No code change is requested by this finding.
