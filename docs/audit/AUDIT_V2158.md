VERDICT: FAIL
Audited Commit SHA: e5888647
P0: 1 | P1: 6 | P2: 2 | P3: 0

# AUDIT-V2158 — Surgical guide sterilization and thermal warpage

**Hold merge.** Contradictory steam protocols can earn PASS. Both runtimes also fail the projected suite at test 10. Verification covers synthetic checks and local headless demo smoke only. No physical sterilization, clinical validation, Windows workstation or GUI testing.

## Reproduction key

`E` = `ivn/guide_sterilization_qc.py`, `S` = `slicer/ImplantVN/ImplantVNLib/logic/guide_sterilization_step.py`, `T` = `tests/test_v2_158_guide_sterilization_and_thermal_warpage_qc.py`. Use T's imports and helpers at lines 18–152. Each probe starts fresh. All findings reproduced on both runtimes.

```python
import ivn.review
A, C, G, H = _autoclave_resin, _default_cycle, _default_geom, _default_thr
D = guide_sterilization_diagnostics
def Q(r=None, c=None, g=None, h=None, case="STR-46"):
    return evaluate_guide_sterilization_qc(r or A(), c or C(), g or G(),
                                          thresholds=h or H(), case_id=case)
q = Q()
```

## Blocking findings

**P0-1 · A method label can bypass the resin's permitted cycle.** E:522–538, 555–572, 849–859 and S:261–278, 398–406 compare method membership and numeric maxima separately. `Q(A(allowed_methods=("steam_121c",)), C(peak_temp_c=134.0))` passes despite the profile excluding the 134 cycle. Conversely, `Q(A(max_certified_temp_c=55.), C(method="steam_134c", peak_temp_c=25.))` passes. Even `Q(c=C(exposure_min=0.))` passes. Changing `q.cycle`'s exposure or peak to `0.0` via `object.__setattr__` survives `q.validate()` and `D([q])` with QC validation disabled. Require positive exposure and internally consistent method-specific cycle data in both paths. Reject unresolved compatibility without inventing clinical defaults.

**P1-1 · Missing numeric data becomes usable measurement data.** E:181–189, 210–218 call `.item()` on ndarray subclasses. `Q(c=C(peak_temp_c=np.ma.masked))` persists `0.0` and passes. `C(planned_cycles=np.ma.array(1, mask=True))` persists 1 and also yields PASS. The lost mask cannot be recovered downstream. Reject masked inputs before conversion.

**P1-2 · Coincident sleeves remove the entire span budget.** E:351–375, 633–641, 796–831 and S:284–298, 364–391 only count points. `z=Q(g=G(sleeve_points_lps=((0.,0.,0.),)*2))` reports two sleeves, zero span, zero drift and `D([z])["overall_status"] == "PASS"`. Reject duplicate anchor locations in multi-sleeve input. Preserve the intentional single-sleeve case in T:198–209.

**P1-3 · Aggregation mixes cases.** S:478–480, 546–555, 576–595 checks site uniqueness alone. `D([Q(case="CASE-A"), Q(case="CASE-B", g=G(site_id="IMP-16"))], case_tag="CASE-A")` returns PASS with two passing sites. Require a single case identity across rows before aggregating. A display tag can remain a separate alias.

**P1-4 · Forged review graphs pass the projected integration.** S:524–528 checks only `isinstance`. On main, `ivn/review.py:88–93,236–245,261–266` defines eight fields, an owned `_AuditLogList` and the `log` property. A valid graph stayed unchanged. For each mutation below start with `g=ReviewGraph()` and call `D([q], review_graph=g)`. Every call returned PASS. Restore class changes between probes.

| Mutation | Minimal reproduction |
|---|---|
| Legacy or incomplete storage | `g.__dict__={"a":{},"log":[]}` or delete any one of the eight fields |
| Wrong log or owner | `g._log_entries=[]` or `g._log_entries=ReviewGraph().log` |
| Lost or substituted descriptor | `del ReviewGraph.log` or `ReviewGraph.log=property(lambda s:s._log_entries)` |
| Shadowed owner | `ivn.review._AuditLogList._owner=property(lambda s:g)` after construction |
| Non-plain keys | `vars(g)[_EvilStr("a")]=vars(g).pop("a")` or add T:711's artifact then `g.a[_EvilStr("seg")]=g.a.pop("seg")` |
| Subclass | `g=type("Sub",(ReviewGraph,),{})()` |

Validate exact graph type, storage and key types, descriptor identity and raw log ownership without mutating the graph. This finding concerns acceptance of invalid context. No approval transition occurred.

**P1-5 · Lowercase F06 text survives the shared guard.** E:131–141 and S:78–88, 583–610 use the canonical guard. For `x="sitehu"` or `"sitehu850"`, `D([Q(A(resin_code=x), C(cycle_id=x), G(site_id=x), case=x)], case_tag=x)` echoes the input five times with PASS and `phi_free=True`. Projected `ivn/phi_f06_guard.py:588–593,1092–1106` rejects `SITEHU850` but misses this lowercase form. Fix centrally. HEAD also echoes `x.a.m_850`, `R46Xam850`, and `0x0010|0x0020`. The projection rejects all three without echo across resin, cycle, site, case, tag and a forged case with `validate` disabled.

**P1-6 · Projected test 10 fails before its duplicate assertion.** T:743–748 calls `G(site_id="ＩＭＰ－４６")`. E:590, 141 propagates `GuideSterilizationQCError: site_id: FORBIDDEN_UNICODE_CATEGORY` under projected `ivn/phi_f06_guard.py:1113–1119`. Running T with `-k test_10` reproduces it. Keep this as a constructor rejection test. Verified that `ＩＭＰ－46` with ASCII digits constructs successfully and collides with `IMP-46` at S:548–550.

## Other findings

**P2-1 · Extreme accepted strain breaks rigid invariance.** E:122–124, 793–825, 863–864 and S:361–385, 409–410 amplify projection roundoff. The following synthetic zero-drift case changes PASS to `ARCH_SPAN_WARPAGE_EXCEEDED` on both runtimes. All 16 seeds 15800–15815 flipped at both 1,000 and 5,000 mm. Peak spurious drift was below 4.31e-8 mm. Bound unsupported inputs or flag numerical uncertainty at the boundary.

```python
r = A(linear_thermal_warpage_pct_xy=100., linear_thermal_warpage_pct_z=0.,
      max_certified_cycles=100000)
c = C(planned_cycles=100000)
h = H(max_arch_span_drift_mm=0., max_sleeve_bore_drift_mm=500000.)
p = np.array([[0.,0.,0.], [0.,0.,40.]])
R = _random_so3(15800)
Q(r,c,G(sleeve_points_lps=p),h)  # PASS
Q(r,c,G(sleeve_points_lps=p@R.T + 5000*R[:,1], build_up_axis_lps=R[:,2]),h)  # FAIL
```

**P2-2 · Rejected iterables can echo arbitrary input.** E:274–282, 364–371 iterate unsupported containers before raising. `def bad(): raise RuntimeError("x.a.m_850"); yield` followed by `G(sleeve_points_lps=bad())` or `G(build_up_axis_lps=bad())` propagates the raw RuntimeError and marker. Reject unsupported types without iteration.

## Verification record

- `HEAD == team/V2-158 == e588864763f66842ad0671ff623d39f7cc0f89b9`. Four additions relative to merge base `34ed3887`, zero contract edits. Clean `git diff --check` and `git diff --check main...HEAD`. `git merge-tree --write-tree main HEAD` against `9d91bb54bcc015b7169211b017c0452437824fa8` returned `faad131cb7eb7f751c7fc74c42a9b1da61ad3a27` without conflicts. The projection loaded changed Python modules from tree blobs in memory before imports. No checkout or merge.
- Both runtimes parsed all three Python files with Python 3.9 grammar. `scripts/check_portability.py ivn slicer scripts` found zero violations, `scripts/check_windows_readiness.py ivn slicer scripts` found zero across 276 files and `scripts/check_wp_gate.py --wp V2-158 --base main` passed. Rechecked the Slicer gate with native ARM64 Git because Rosetta's Git launcher failed. The branch diff contained four paths.
- Both imported `ivn` and `ImplantVNLib` from this worktree. Used `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` with `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` set to `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. PythonSlicer imported pytest 8.4.2 and dependencies directly from cached wheels. No installation.

| Targeted pytest suite T | HEAD | Projected main | Skips |
|---|---|---|---|
| Shared .venv 3.14.6, NumPy 2.5.5, pytest 9.2.0 | 11 passed (-n 1) | 10 passed, 1 failed (in-process) | 0 |
| Headless PythonSlicer 3.9.10, NumPy 1.26.4 | 11 passed | 10 passed, 1 failed | 0 |

| Synthetic or local check | Expected | Observed on both runtimes |
|---|---|---|
| 40 mm span, 5 mm bore, steam / cold profiles | Drift and bore in mm of 0.060 / 0.015 and 0.032 / 0.006 | Both matched and passed. Cold resin with steam at 134 failed method and temperature |
| 54 mm XY, 10 mm Z, two cycles | Drift `hypot(.216,.120)`, bore 0.060 mm | 0.2470951234 and 0.060 mm, FAIL on span, bore and clearance |
| 16 rotated poses each at 1,000 / 2,500 / 5,000 mm | Same reasons and metrics | Zero flips, span error < 2.5e-13 mm, drift error < 1.6e-15 mm |
| real_lower / real_upper, T:797–856 | Steam PASS, incompatible cold profile FAIL | Both matched, spans 44.5803 / 46.1894 mm, steam drift 0.06730 / 0.06931 mm, bore 0.015 mm. Additional projected 5,000 mm check passed |

All four input specs require explicit fields. No hardcoded clinical defaults found. The model uses supplied per-cycle XY/Z percentages and a worst-axis bore estimate. Changing only the method and temperature leaves strain unchanged for the same profile. Demo anchors came from teeth masks, with synthetic cycle and resin parameters.

Missing constructors raised TypeError. All 36 scalar probes combining None, bool, NaN, ±Inf and oversized integers across six fields failed closed. Both QC validation and independent diagnostics rejected 15 forged metrics, flags, reasons or nested fields with all five public validators disabled for the diagnostics pass. PASS, FAIL and empty UNKNOWN payloads serialized with `allow_nan=False` and retained `ESTIMATED`, `draft_ai`, `requires_doctor_confirmation=True`, `phi_free=True` and `approval="not_approved"`.
