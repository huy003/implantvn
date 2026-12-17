VERDICT: FAIL
Audited Commit SHA: 64f44b94
P0: 0 | P1: 5 | P2: 2 | P3: 0

# AUDIT-V2155 · Primary stability and immediate loading

**Hold merge.** Both runtimes reproduced the findings below. All examples use synthetic identifiers and the supplied test thresholds. The projected tree still exhibits all seven findings.

## Reproduction setup

- C = `ivn/primary_stability_loading_qc.py`
- W = `slicer/ImplantVN/ImplantVNLib/logic/primary_stability_loading_step.py`
- T = `tests/test_v2_155_primary_stability_and_immediate_loading_qc.py` (fixtures at 101–144)

Run from the worktree with the root and `slicer/ImplantVN` on the import path and pytest available. Start each probe with fresh objects.

```python
import runpy
from dataclasses import replace as R
from ivn.primary_stability_loading_qc import evaluate_primary_stability_loading_qc as E
from ivn.review import ReviewGraph as G
from ImplantVNLib.logic.primary_stability_loading_step import primary_stability_loading_diagnostics as D
f = runpy.run_path("tests/test_v2_155_primary_stability_and_immediate_loading_qc.py")
A, h = f["_all_on_4_sites"], f["_default_test_thresholds"]()
def full(s, **kw):
    return E(s, thresholds=h, loading_mode="splinted_full_arch", **kw)
q = full(A())
```

## Blocking findings

1. **P1 — F06 and DICOM identifiers survive export.** C 204–215, 461, 892, 938–952 and W 128–138, 368, 443, 607, 683–705 delegate to a shared guard with gaps (projected `ivn/phi_f06_guard.py` 206–217, 486–498, 987–1001). For each `x` in `("sitehu=850", "D2Bone", "(0002,0003)=X", "(3006,0024)=X")`, run `D(full([R(A()[0], site_id=x)] + A()[1:], case_id=x), case_tag=x)`. All three fields echo `x` under `phi_free=True` and `PASS`. The numeric tags identify MediaStorageSOPInstanceUID and ReferencedFrameOfReferenceUID. HEAD also echoes `(0010,0010)` and `0010|0020`, which projected main rejects. Harden the shared guard and retest all three entry points. No voxel-to-HU fabrication or density-based scoring was found.

2. **P1 — Missing measurements can bypass configured checks.** C 625–644, 671–698 and W 265–281, 298–327. Set `s = [R(x, measurement_source="clinician_rfa_isq", insertion_torque_ncm=None) for x in A()]`. Both `D(full(s))` and `D(full(A()[:1] + s[1:]))` return `PASS`. The first skips all torque checks. The second tests the four-site mean limit using just one value, 38 N·cm. Conversely, `full([R(x, measurement_source="clinician_torque_wrench", isq_value=None) for x in A()])` passes without ISQ. T 209–239 explicitly permits single-modality PASS for single sites. That behavior conflicts with this audit's missing-data requirement. Enforce required measurements independently of the source label and return `UNKNOWN` for incomplete coverage absent a hard failure.

3. **P1 — Duplicate or collinear platforms earn full-arch PASS.** C 581, 613–619, 646–653, 680–698, 906–914 and W 222, 254–259, 283–290, 308–327. Run `full(A(coords=[(x,0,0) for x in xs]))` for `xs=(-18,-18,18,18)` and `xs=(-18,-8,8,18)`. Both count four supports and report 36 mm, `IMMEDIATE_LOADING_CANDIDATE`. The first has only two distinct platforms. Both have zero support area and zero A-P spread. Reject duplicated support and gate degenerate full arches before recommending a protocol. Projected `ivn/ap_spread_qc.py` 896–903 flags both.

4. **P1 — Same-side distance satisfies the cross-arch minimum.** C 613–619, 646–653, 682–685 and W 254–259, 283–290, 310–314. Run `full(A(coords=[(-1,-14,0),(-1,14,0),(1,0,0),(2,0,0)]))`. The right-right distance is 28 mm. The longest opposite-side pair is only `sqrt(205) ≈ 14.318` mm, below the supplied 20 mm limit. Both paths report 28 mm and `PASS`. For bilateral full arches, compare the threshold against opposing supports.

5. **P1 — Projected #134 ReviewGraph integrity is unchecked.** W 609–610, 687–688 checks only exact outer type. Projected `ivn/review.py` 88–93, 236–245, 261–266 defines eight fields, an owner-bound `_AuditLogList` and a `log` property. With fresh `g = G()`, apply any one mutation below and call `D(q, review_graph=g)`. Each returns `PASS`, attached true, mutated false. The wrapper ignores graph contents. It did reject a graph subclass. Validate exact keys/types, original descriptor and log ownership before reporting attachment.

   - Replace state with `vars(g).clear()` followed by `vars(g).update(a={}, log=[])`.
   - Set `g._log_entries = []` or `g._log_entries = type("Bad", (list,), {})()`.
   - Use `EvilStr = type("EvilStr", (str,), {})` and `vars(g)[EvilStr("a")] = vars(g).pop("a")`, or set `g._graph_nonce = EvilStr("spoof")`.
   - In isolated processes run `del G.log` or `G.log = property(lambda self: [])` after creating the graph.

## Other findings

6. **P2 — ISQ domain disagrees with the exported scale.** C 5, 385–386, 426–427 and W 406–407, 465–466, 666. `D(E([R(A()[0], isq_value=0.5)], loading_mode="single_unsplinted", thresholds=R(h, min_single_site_isq=0.5)))` gives `PASS` with `ISQ_1_100`. Enforce the declared lower bound on both inputs and thresholds.

7. **P2 — Reverification emits an impossible negative span.** C 344–345, 817–819 and W 212–213, 561–564. Set `z = E(A()[:1], loading_mode="single_unsplinted", thresholds=h)`, then `object.__setattr__(z, "cross_arch_span_mm", -1e-12)`. `z.validate()` succeeds and `D(z)["cases"][0]["metrics"]["cross_arch_span_mm"]` emits the negative value even with QC validation patched to a no-op. Check domain before tolerance and serialize recomputed values. Verdict unchanged.

## Verification

- `HEAD == team/V2-155 == 64f44b94ea6dd8df39a6ef6fcd87bd5ad74a98bc`. Merge base `34ed3887`. Four additions (C, W, T, DONE), zero changes in `tests/contracts/`. Both working and branch `git diff --check` clean. `git merge-tree --write-tree main HEAD` exited 0 against `1a0cc9da7fc281f31423a78045c183f66d69f6a7`, tree `843e44dc313f5a680df3907949cd63459f1602ab`. A Python import hook loaded projected `ivn` and `ImplantVNLib` blobs directly from Git. No checkout or merge.
- Both runtimes resolved HEAD imports locally. Python 3.9 AST parsed C/W/T. `check_portability.py ivn slicer scripts` reported 0 violations, `check_windows_readiness.py ivn slicer scripts` 276 files and 0 findings, `check_wp_gate.py --wp V2-155 --base main` OK. Verified Slicer's Git saw all four files using the native CommandLineTools Git binary.

| Runtime | HEAD targeted pytest | Projected targeted pytest |
|---|---|---|
| Shared .venv 3.14.6 | 46 passed, 0 skipped, `-n 1` | 46 passed, 0 skipped, serial |
| Headless PythonSlicer 3.9.10 | 46 passed, 0 skipped | 46 passed, 0 skipped |

- PythonSlicer used existing pytest 8.3.5 via `PYTHONPATH`, no installation. T 717–720 uses U+00B2, which constructs and triggers duplicate rejection. A separate `SITE１` U+FF11 probe constructs on HEAD and fails on projected main (`ivn/phi_f06_guard.py` 620–630, 1009–1014). No fixture broke.
- `clinician_both` with either or both readings missing gave `UNKNOWN` absent hard failures. NaN in either reading was rejected. Explicit CBCT sources, standalone HU and D1–D4, PatientName and PatientID probes were rejected without echo. All ten protocol parameters are required. No hardcoded clinical limits found. Twelve forged aggregate, verdict, ID and safety-field probes were rejected by core and independently by W with `validate` disabled. Valid payloads preserved `ESTIMATED`, `draft_ai`, doctor confirmation and `phi_free`, and serialized with `allow_nan=False`.
- At a 36 mm threshold, 16 poses each at 1000, 2500 and 5000 mm retained PASS with worst absolute error `5.33e-13` mm. V2-155 has no A-P or cantilever input (C 449–456, 501–510, 871–877). Independent projected `evaluate_full_arch_ap_spread_qc` (1041–1050) on A() with +Z axes, −Y anterior, endpoint (18,10,0) and `ApSpreadThresholds(1,1,10,1,45,1)` yielded 12 mm A-P, 20 mm cantilever, ratio 5/3 and FAIL, stable at 1000 and 5000 mm. V2-155 alone returns PASS and cannot certify cantilever clearance.
- **Tier** — Synthetic adversarial tests and local headless smoke only. Both runtimes used `LANG=LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1` and both requested bundle variables pointing at the local demo directory. T 966–1038 used mesh-derived points with synthetic mechanical readings. Lower 53.091706 mm and upper 61.286988 mm passed, unilateral subsets failed, valid graphs stayed unchanged. Additional projected 5000 mm replay drift stayed below `1.2e-13` mm. No Windows workstation, interactive UI or clinical validation.
