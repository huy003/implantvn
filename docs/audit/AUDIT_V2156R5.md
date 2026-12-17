VERDICT: FAIL
Audited Commit SHA: 33672a10
P0: 0 | P1: 1 | P2: 0 | P3: 0

# AUDIT-V2156R5 — V2-156 R6 delta

Hold sign-off for one projected integration failure. Both R4 geometry findings are closed on the tested matrix.

## P1-1 — Slicer diagnostics accept malformed V2-138 review graphs

On both runtimes in the projected tree, `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py:466–467,866–867` checks only `isinstance` and reports every non-null accepted graph as attached. Reproduce with the V2-156 test module imported as `t`.

```python
qc = t.evaluate_guide_export_package_qc(
    *t._make_hollow_cylinder_mesh(), embossed_label=t._default_label(),
    sleeve_bom=[t._default_bom_entry()], thresholds=t._default_thresholds())
g = t.ReviewGraph()
del vars(g)["_log_entries"]
d = t.guide_export_package_diagnostics(qc, review_graph=g)
print(d["status"], d["review_graph_attached"])  # PASS True
```

Expected `GuideExportPackageStepError`. The same result occurs with an instance reduced to legacy `{a, log}`, an added shadow `log`, plain list, tuple, another graph’s log, an `EvilStr("a")` key, or graph/log subclasses. A bare dict is rejected. Diagnostics remain `draft_ai` with doctor confirmation required. No approval was granted.

Require exact graph type, eight plain-string instance keys, the genuine `log` property and exact `_AuditLogList` bound to this graph. Reject malformed attachments before emitting diagnostics. Preserve valid graphs and `None`.

## Independent replay on HEAD and in-memory projected merge

- Both Python 3.14.6 and headless PythonSlicer 3.9.10 ran 97 checks per tree, 388 total. Core and Slicer status and reasons agreed. All probe meshes were watertight with zero self-intersections. Radius tolerance was 0.05 mm.
- **R4 P0-1 closed.** Independently triangulated 32-sided tunnels with 11.25°, 45° and 90° windows at z ∈ [−2, −1] mm, d ∈ {6.05, 8, 12} mm, identity and Rodrigues (2, −3, 1), 0.813 rad at shifts (s, −s, s), s ∈ {1000, 5000} mm. Per run all 27 pinholes of radius 0.05 mm failed solely with `SLEEVE_BORE_MISSING_OR_OBSTRUCTED`. All 27 open controls and 27 with an added disconnected box at z ∈ [−25, −21] passed. Error matched 2.5(1 − cos(π/32)) = 0.01203818 mm.
- **R4 P2-1 closed.** At (z, zs) = (5000.0003, 5000.00028) and (5000.00045, 5000.00044) mm, the 64-sided source error was 0.00301136 mm. Radii 2.65 and 2.551 flagged `STL_FLOAT32_QUANTIZATION_DEGRADATION` with `stl_float32_safe=False`. Direct `<f4` failed with `SLEEVE_BORE_RADIUS_MISMATCH` at 0.15000010 and 0.05100012 mm. Radii 2.54 and 2.549 passed both, with rounded errors 0.04000012 and 0.04900008 mm.
- Projected `ivn/review.py` and `ivn/phi_f06_guard.py` matched main blobs. Valid eight-field graphs and deep copies retained log ownership, events, digest and approval state. Guard, core ID and Slicer tag rejected `x.a.m_850` and `R46Xam850` without echo and accepted `exam_123`.

## Verification

- `HEAD == team/V2-156 == 33672a101197fb9f5a07d51d9fd7bae84597b6c8`. Zero contract edits. `git diff --check` and `main...HEAD` clean. `git merge-tree --write-tree main HEAD` clean at main `973cdddd`, tree `ee181cad08f6627277a8545f027a26c383e41ed1`. Loaded projected Python modules from Git in memory without checkout or merge.
- HEAD imports resolved under `AUDIT-V2156/ivn` and `AUDIT-V2156/slicer/ImplantVN/ImplantVNLib`. Full `tests/test_v2_156_guide_export_package_and_bom_qc.py` with `-n 1` passed 65/65, zero skips on each runtime (97.65 s and 297.68 s respectively). PythonSlicer used cached pytest 8.4.2 and xdist 3.9.0 with an in-memory Python 3.9 type-alias adaptation and one xdist assertion-rewrite warning. No installs.
- Both runtimes passed Python 3.9 AST parsing of all three Python files, `check_portability.py ivn slicer scripts` (0 violations), `check_windows_readiness.py ivn slicer scripts` (276 files, 0 findings) and `check_wp_gate.py --wp V2-156 --base main`.
- Local headless sample smoke via `IMPLANTVN_DEMO_BUNDLE_DIR`, `LANG=LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1` on `real_lower` and `real_upper` rejected open IOS with `MESH_TOPOLOGY_INVALID`. Synthetic guides at sample arch centroids passed with 1000 mm pose drift below 1e−11. Module-level evidence only. No segmented-guide end-to-end, GUI, Windows, printing or clinical validation.
