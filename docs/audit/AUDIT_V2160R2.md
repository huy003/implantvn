VERDICT: FAIL
Audited Commit SHA: 8fbfbb0d
P0: 1 | P1: 1 | P2: 1 | P3: 0

## V2-160 delta sign-off

Hold sign-off. All three previous repros are fixed on HEAD. A new sliver case falsely passes on both trees. Two integration issues cause four projected test failures on each runtime.

### P0-1 — Recentering changes a clearance decision

`ivn/frenum_palatal_extension_qc.py:1055,1328–1330,1559,1880`. Use the following variant of AUDIT_V2160R P0-1 with the test module’s transform helper.

```python
L, h, req = 1e9, 10., .5
V = np.array([[0.,0.,0.],[L,0.,0.],[.51234567*L,h,0.],[.39*L,.25*h,.12*L]])
F = np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
p = np.array([.45*L, .34*h, -.049999999*h])
R, t = _random_se3(21619, t_norm=1000.)
vertices, x, y = V @ R.T + t, R @ p + t, R @ (p - [0.,0.,1.]) + t
```

Evaluate `vertices, F` with one `mental_nerve_emergence` polyline (ID `MNT`, required `req`), endpoints `(x,x)` or `(x,y)`, thresholds `(0.,req,0.,1.5,12.)`, thickness 2, depth 5 and no plane. Call diagnostics on `[qc]` without a graph.

Both endpoint forms give valid topology and **PASS/PASS** on both runtimes and trees. Exact transformed-input clearance **0.49999999619334146 mm** is below the tolerance-adjusted floor **0.499999999 mm** (lines 146–147,720–721). Expected FAIL/FAIL.

The rational oracle projects onto face 012 and verifies supporting planes against all four vertices and both endpoints before the final square root. On HEAD the same oracle gives 0.5000000009836864 after first centering and **0.5000000155909198** on final centered inputs, exactly matching QC. Recheck ambiguous decisions using original coordinates. This is an extreme allowed scale, with no inference about clinical frequency.

Sweeping seeds 21600–21631 with this gap gave 2 false passes at 21619 and 2 false failures at 21621 per 64 trials on each tree/runtime.

### P1-1 — Projected diagnostics reject a valid ReviewGraph

`slicer/ImplantVN/ImplantVNLib/logic/frenum_palatal_extension_step.py:162–166`. In the projection, `frenum_palatal_extension_diagnostics([], review_graph=ReviewGraph())` raises `review_graph: MALFORMED_CONTAINERS`. Omitting the graph returns UNKNOWN. Verified #134’s eight instance fields and `log` property returning `_log_entries` of type `_AuditLogList`. The exact built-in list check rejects it. Support the canonical container while preserving read-only validation. This breaks test_10 and both test_11 cases.

### P2-1 — Projected test_07 assumes a disallowed identifier is constructible

`tests/test_v2_160_frenum_and_palatal_extension_qc.py:920,924–926,932–939`. Constructing the first spec for `"FRN\uff11"` raises `relief_id: FORBIDDEN_UNICODE_CATEGORY` before the duplicate check. Main’s `ivn/phi_f06_guard.py:620–623,1009–1014` rejects non-ASCII digits. Test early rejection separately for relief and case IDs and retain allowed normalization pairs. Keep the guard strict.

## Verification

- HEAD = team/V2-160 = `8fbfbb0d7996f43248a6e793890f1bb59dbf4c5e`. Zero contract edits. Clean `git diff --check` and `git merge-tree --write-tree main HEAD` against `3f661905`. Loaded projected `ivn` and `ImplantVNLib` sources from tree `885918f8` in memory. Verified review and guard blobs match main and the test blob matches HEAD.
- Full module above, zero skips. Shared .venv 3.14.6 (`-n 1`) and headless PythonSlicer 3.9.10 (serial, existing pytest 8.3.5) each passed 49/49 on HEAD. Serial projection on each passed 45/49. Both imported the audit worktree on HEAD.
- Independent probes per tree/runtime at 1000 mm translation. Original slivers (L=100, seeds 21600–21631 and L=1e9, seed 21611, both endpoint forms) failed correctly 66/66. Acute and near-edge variants (seeds 22700–22707, h/L from 2e-9 to 2e-4) matched the rational oracle 64/64. Core and graph-free diagnostics agreed throughout.
- Original tetrahedra untransformed and at seeds 22800–22815 gave invalid topology at contact and −0.001 mm, PASS at +0.001 mm (51/51). Exact transformed volume checks on indexed and exploded boxes (16000–16015 and 22900–22915) passed 64/64, max error <3.6e-13 mm³. PythonSlicer seed 16007 measured 1439.999999999987 mm³, within 2.3e-14 of exact.
- Both runtimes passed Python 3.9 AST on all three Python files, portability (0 violations), Windows readiness (276 files, 0 findings) and `check_wp_gate.py --wp V2-160 --base main`.
- Tier is synthetic plus macOS headless module smoke with local real_lower/real_upper bundles, UTF-8 en_US locale and PYTHONUTF8=1. Raw open scans failed closed. Synthetic slabs based on scan bounds passed controls and failed intended violations. Projected smoke stopped at graph attachment. No GUI, Windows execution or clinical validation.
