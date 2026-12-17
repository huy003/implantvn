VERDICT: FAIL
Audited Commit SHA: e8955f55
P0: 0 | P1: 1 | P2: 0 | P3: 0

# AUDIT-V2107R4 · V2-107 delta sign-off

Hold sign-off for **P1-1R2**. All 13 R3 inputs now fail closed. Other split F06 and DICOM tokens still appear verbatim in diagnostics marked `PASS` and `phi_free=True` on both runtimes.

## P1-1R2 · Identifier echo

Using the V2-107 test module helpers, run each synthetic input `x` separately.

```python
v, f = _make_annular_ring(2.60, 4.50, 4.0, n_seg=32)
def qc(**kw):
    return evaluate_guide_sleeve_bore_fit_qc(v, f, _default_spec(**kw))

a = sleeve_bore_fit_diagnostics(qc(sleeve_id=x))
b = sleeve_bore_fit_diagnostics(qc(), case_tag=x)
assert a["sleeves"][0]["sleeve_id"] == x == b["case_tag"]
assert all(d["overall_status"] == "PASS" and d["phi_free"] is True for d in (a, b))
```

Both assertions held on Python 3.14.6 and PythonSlicer 3.9.10 for every echo below. Expected `SleeveFitQCError` or `GuideSleeveQCError` with no input echoed.

| Synthetic inputs | HEAD | Projected merge |
| --- | --- | --- |
| `x.a.m_850`, `SITE-X.A.M-850`, NFD of `x.á.m_850`, `Ｘ．Ａ．Ｍ＿８５０` | Echo | Block |
| `850x.a.m`, `850 x.á.m`, `850-X.A.M` | Echo | Echo |
| `0010,0x 0010`, `0010,0x_0010`, `0x0010, 0x 0010` | Echo | Echo |
| `850xam`, `850 xám`, `xám: 850`, `0010,0x0010`, `0x0010, 0x0010` | Block | Block |

- `ivn/sleeve_fit_qc.py:421–423` and `guide_sleeve_qc_step.py:418–420` require contiguous `xam`. On main, `ivn/phi_f06_guard.py:536–537` recognizes separators within the token only when the number follows. Match split tokens in both orders while preserving word boundaries for `exam_123`.
- `_DICOM_TAG_SEP` at core line 278 and step line 282 permits separators before the optional element prefix, then requires four adjacent hex digits immediately after `0x`. Handle separators after that prefix too.

## Verification

- HEAD = `team/V2-107` = `e8955f5550cbf68ebbf4f4073a47eaacd35c6628`. Zero contract edits from R3 or branch base. `git diff --check` clean for worktree, R3 delta and `main...HEAD`. `git merge-tree --write-tree main HEAD` clean against `e61d044d`, tree `cee9828e`.
- On both trees and runtimes the 60-input matrix covered the 13 R3 inputs, all 13 requested extensions and 34 additional variants. HEAD blocked 53/60 and projection 57/60 with zero echo on rejection. Follow-up reproductions above include three further echoes common to both trees.
- Checked spec construction, core evaluation with an independently modified spec, diagnostics with matching modified QC and nested IDs, and separate `case_tag` calls. Only diagnostics takes `case_tag`. All 11 controls passed verbatim with `phi_free=True` including `exam_123`, `IMP-46`, `R46-Sleeve`, `Chụp thử 1`, `Phục hình thử 2`, `Cavity_1`, `guide_01`, `MAX-14` and three NFD labels.
- Projected imports used Git blobs in memory for changed modules and main’s `review.py` and `phi_f06_guard.py`. Core, step and test bytes matched the tree. #134 V2-138 (`a1fa5e2d`) passed with eight graph fields, `log` property and `_AuditLogList`. Artifacts, log identity/content and events stayed unchanged.
- Full V2-107 pytest module, .venv 3.14.6 then headless PythonSlicer 3.9.10, HEAD `-n 1` **108/108** each (70.65 s, 109.21 s), projection in-process **108/108** each (68.48 s, 108.36 s), zero skips. Imports resolved to `AUDIT-V2107`. Slicer used existing external pytest 8.3.5, xdist 3.6.1 and execnet 2.1.2 without installation.
- Both runtimes passed 3.9 AST parsing for all three Python changes, portability (0 violations), Windows readiness (302 files, 0 findings) and `check_wp_gate.py --wp V2-107 --base main`.
- **Tier** · macOS headless analytical checks and local `real_lower` / `real_upper` smoke on both runtimes with `LANG=LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1` and the supplied bundle directory. Synthetic collars in estimated bundle poses passed at 1.9976 mm wall. The 0.1 mm slot failed at 357.753° enclosure in both. ESTIMATED / draft_ai only. No patient-derived guide measurements, GUI, native Windows or clinical validation.
