VERDICT: PASS

Audited Commit SHA: 7512af640379199f4f0900eba6532ee39211b9a8

Finding Counts: P0: 0 | P1: 0 | P2: 1 | P3: 2

# AUDIT-V2169R3 · V2-169 R4 delta

Both R2 P1 findings and the R2 DICOM P2 are closed on both runtimes. Technical sign-off follows the prior V2-169 P0/P1 blocking rule. **One new P2 regression** affects quantitative gray-value labels. The two R2 P3 observations persist.

## Open findings reproduced on both runtimes

| ID | Evidence and follow-up |
|---|---|
| **P2-1 · F06 regression** | In the R4 eight-entry test at `tests/test_v2_169_astra_p1_canal_casestore_sinus_bridge_hotfix.py:1720–1809`, substitute `x.a.m_850`, `SITE-X.A.M-850` or `R46Xam850` for the bad ID. All eight accept each string. The bridge and Ti-base summary echoes both IDs with `PASS` and `phi_free=True`. The sinus summary also echoes the site ID with `phi_free=True`. Even `xám: 850` passes the Unicode routes. Replaying the eight production modules from `git show 1c5f235a:<path>` in memory showed only the standalone guard accepted these inputs before R4. This reopens the original P2-5 gray-value issue, with no patient identifiers involved. |
| **P3-1 · Pathless continuity** | R2's mirrored 10 mm excursions still report a 1 mm gap at a 0.5 mm corridor. The flat control returns 1 mm while the 8 mm rise over 26 mm returns `canal_terminal`. Separate local excursion from component slope in `ivn/canal.py:1263–1284`. |
| **P3-2 · Area rounding** | For XYZ rotation (25°, 40°, 15°), bridge area `16 − 1e−12` mm² fails at the origin and passes translated by (1000,1000,1000) mm. Exact 16 passes and `16 − 5e−12` fails at both poses. Document the float64 rounding envelope at `ivn/bridge.py:2868–2882`. |

R4 removed the compact `xam[0-9]+` check. Its replacement requires an intact token, a left boundary and a limited separator set. See `ivn/phi_f06_guard.py:534–541`, `ivn/bridge.py:639–654`, `ivn/crown_tibase.py:2070–2085`, `ivn/graft_region.py:1205–1236` and Slicer logic `multi_implant_step.py:654–669`, `sinus_step.py:672–699`. Restore separator and prefix coverage centrally with regression controls for `exam_123` and clean Vietnamese labels.

## R2 replay

Used the inline fixtures in [R2](AUDIT_V2169R2.md) with the R4 assertions. Results matched across runtimes.

- **P1-1** · The intact analytic clearance was 2.5 mm, measured 2.499999999998992 mm on both routes. A 5 mm gap at a 1 mm limit blocked directly and through `CanalSafetyConfig.from_mask → measure_safety`. Adding a connected parallel segment 5 mm away, outside the 4 mm corridor, still gave `canal_gap` and null effective clearance on both routes. The transformed detour and all five staircase probes blocked.
- **P1-2** · 48 prior rows plus 21 R4 rows × 8 entries gave 552 rejections per runtime with zero input echo. Covered the shared guard, bridge, crown, graft, both multi-implant summary IDs, sinus defect and site. This includes `FullName: DEMO-Q7`, `Passport-TEST42`, `BN-TEST42`, `demo@123.vn`, `demo@exam\ufe0fple.org`, small capitals, non-ASCII digits and ratio colons. All 134 Vietnamese letters in grouped NFC/NFD labels, `Hàm dưới: răng 46`, `Vị trí: răng 36` and `độ_nghiêng_30` round-tripped on Unicode routes. Graft and sinus retain their existing ASCII-only technical ID contract. `exam_123` passed all eight entries.
- **P2-1** · After actual pydicom byte round trips with de-identification evidence, synthetic `PatientName: DEMO-Q7` remained readable in SR `ContentSequence[0].TextValue` and CT `StudyDescription`. Scanning file meta and dataset returned the corresponding tag without echoing the value. Nested PersonName and a 70 KB encapsulated document were flagged, clean control returned `[]`. The on-disk and two-level SR tests passed. Six strict JSON controls blocked.

## Scope and verification tier

- `team/AUDIT-V2169` HEAD equals `team/V2-169-P1-CANAL-CASESTORE`. The 12 paths in `1c5f235a..HEAD` exactly match `FILES_R4` in the V2-169 handoff. Zero contract edits in the delta or `main...HEAD`. Merge base `c005413417a26419e3e9e103e7c82edf30e8d65b` includes #140, #141, #143 and #147. Local main advanced two commits to `f5840c540e69b9d271340cd8751051768566b3cb`. `git merge-tree --write-tree main HEAD` exited 0 with tree `61b13a526578277129f3541b21e1cc3fabca0211`. Both diff ranges passed `git diff --check`. Tests ran on HEAD.
- Both runtimes resolved `ivn.__file__` to `AUDIT-V2169/ivn/__init__.py`. Python 3.9 AST passed for 11 delta and 14 branch Python files. `check_portability.py ivn slicer scripts` found 0 violations, `check_windows_readiness.py ivn slicer scripts` found 0 across 300 files and `check_wp_gate.py --wp V2-169 --base main` returned OK on both. Slicer used Command Line Tools Git directly after the Rosetta launcher failed.
- **Synthetic and headless local technical verification** · `tests/test_v2_{169,108,171,105}_*.py` plus `tests/test_a1132_canal_prosthetic.py` passed **691/691 per runtime**. Shared .venv 3.14.6 / pydicom 3.0.2 took 49.83 s. PythonSlicer 3.9.10 / pydicom 2.4.4 took 111.29 s. Sandbox denied `top` in resource_guard. Used one worker with `-n 1` in .venv and serial pytest 8.4.2 from `/private/tmp/ivn-v201-testdeps` in PythonSlicer without xdist. UTF-8 locale, worktree and Slicer extension on PYTHONPATH, shared demo bundle directory, bytecode and pytest cache disabled.
- **Local BlueSky samples on both runtimes** · Both actual `real_lower` canal components measured 0 mm gaps on constructed station axes. Both in-memory 5 mm cuts blocked. Both `real_upper` air seeds gave RBH `UNKNOWN` and blocked lift. A separate synthetic 4 mm cone at upper spacing passed at 5% uncertainty and rejected 4.2 mm, 4.0000001 mm and 10.1% uncertainty. PythonSlicer VTK boolean and loop relative errors were both 0.0002592 against SDF. No GUI, Windows workstation or clinical acceptance.
