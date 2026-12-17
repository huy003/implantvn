VERDICT: FAIL
Audited Commit SHA: eaa530e8
P0: 0 | P1: 1 | P2: 0 | P3: 0

# AUDIT-V2107R3 · V2-107 R4 delta sign-off

Hold sign-off for **P1-1R2**. Both runtimes rejected every listed R2 regression input. Combining the same token and separator variants still returns the original input in diagnostics.

## P1-1R2 remains open · F06 and DICOM identifiers echoed

Reproduced independently on Python 3.14.6 and PythonSlicer 3.9.10 using the V2-107 test helpers. With `v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=32)`, run each input `x` separately through both fields.

```python
def qc(spec):
    return evaluate_guide_sleeve_bore_fit_qc(v, f, spec)

a = sleeve_bore_fit_diagnostics(qc(_default_spec(sleeve_id=x)))
b = sleeve_bore_fit_diagnostics(qc(_default_spec()), case_tag=x)
assert a["sleeves"][0]["sleeve_id"] == x == b["case_tag"]
assert all(r["overall_status"] == "PASS" and r["phi_free"] for r in (a, b))
```

Both assertions held for **13/13** synthetic variants per runtime. Expected rejection with `SleeveFitQCError` or `GuideSleeveQCError` and zero echo.

- **F06** · `G+Vraw_850`, `BONEH+U_850`, `SITE_H:Uraw`, `G·Vscore`, `H|Umean`, `G Vraw`, `BONEG+V850`. Controls `GVraw_850` and `BONEHU_850` were blocked. In `ivn/sleeve_fit_qc.py:408–418` and `guide_sleeve_qc_step.py:405–415`, split HU/GV patterns require letter boundaries while prefix and metric suffix patterns require contiguous HU/GV.
- **DICOM** · `0x0010,0x0010`, `(0x0010, 0x0020)`, `0010&0010`, `0010%0010`, `0010!0010`, `0010?0010`. Controls `0010,0010` and `0010|0010` were blocked. The separator lists at `ivn/sleeve_fit_qc.py:278–282` and `guide_sleeve_qc_step.py:282–286` omit these punctuation forms and the second hex prefix.

Apply separator handling within HU/GV for supported prefixes and suffixes. Recognize optional hex prefixes on both tag components and punctuation between them. Recheck the two fields independently with the clean-label controls.

## R2 replay and ReviewGraph · both runtimes

| Check | Observed |
| --- | --- |
| P1-1R2 original matrix | 50 F06 and 30 privacy/DICOM/confusable inputs rejected in both layers with zero echo. All 20 clean clinical and Vietnamese labels including NFD preserved verbatim with `phi_free=True`. |
| P2-1R2 closed | Six NFC/NFD, NFKC, dash, ligature and dot duplicate pairs rejected. Distinct `IMP-46` and `IMP-47` accepted together. |
| P2-2R2 closed | Both layers rejected three forged axial and min/max radial metrics differing by 50 mm at 1e14. Fraction checks use 1e-12 mm absolute tolerance. Diagnostics still rejected all three with validation disabled. Consistent large control passed. Scales 1e80 and 1e135 raised `SleeveFitQCError` with zero RuntimeWarnings. |
| P3-1R2 closed | Canonical `DEGENERATE_FACE, BOUNDARY_EDGE` yielded FAIL. Both layers rejected reversed order, including independent diagnostics with validation disabled. |
| #134 V2-138 | Merge `a1fa5e2d` present. Artifact data, log identity/content and events unchanged across PASS, FAIL and exceptions with the `log` property and `_AuditLogList`. Malformed key and tuple-log tests passed. |

## Scope and verification tier

- HEAD and `team/V2-107` matched `eaa530e8e28f3d24f820722b55fc1146d3f71f4a`. Zero contract changes. The literal `4a77cd96..eaa530e8` diff has 443 files. Sync `7840e3ae` brought in 439 from `c0054134`. R4 alone changed exactly `ivn/sleeve_fit_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/guide_sleeve_qc_step.py`, `tests/test_v2_107_sleeve_bore_fit_and_guide_wall_qc.py` and `outputs/agent_mailbox/to_claude/V2-107_DONE.md`. The branch diff also contains three prior V2-107 audit reports.
- `git merge-tree --write-tree main HEAD` clean against main `0e292d08`. `git diff --check`, R4 and `main...HEAD` clean. Six EOF warnings in the literal range were identical before R4, all inherited from the sync.
- Python 3.9 AST checks passed for all three Python files on both runtimes. Portability found zero violations, Windows readiness found zero issues in 302 files, and `check_wp_gate.py --wp V2-107 --base main` passed.
- Both imports resolved to this worktree under `AUDIT-V2107/ivn` and `AUDIT-V2107/slicer/ImplantVN`. Full V2-107 module with `pytest -q -n 1 --tb=short -rs` passed **107/107** on .venv 3.14.6 (75.78 s) and **107/107** on headless PythonSlicer 3.9.10 (103.00 s), zero skips. Slicer used external pytest 8.3.5 and temporary xdist 3.6.1 / execnet 2.1.2. No runtime installation changed.
- **Tier** · macOS synthetic analytical and adversarial checks plus local `real_lower` and `real_upper` smoke on both runtimes, also run directly in headless PythonSlicer with `LANG=LC_ALL=en_US.UTF-8` and `PYTHONUTF8=1`. Synthetic collars placed in each loaded bundle's estimated CBCT_LPS pose passed at 1.9976 mm wall. The 0.1 mm slot failed at 357.753° enclosure on both. ReviewGraph stayed unchanged. Evidence remains ESTIMATED / draft_ai. No patient-derived guide measurement, live GUI, native Windows or clinical validation.
