VERDICT: FAIL
Audited Commit SHA: e6f5ef33
P0: 0 | P1: 6 | P2: 1 | P3: 0

**Hold merge.** Both runtimes passed 32/32 on the branch and failed the same four tests on the projected merge. Both also accepted unsupported frameworks and echoed lowercase F06 markers.

## Scope and verification

- `HEAD == team/V2-159 == e6f5ef338c62c1c19c0d79b978b3dffbb095409e`. Four additions since `34ed3887`, zero contract edits. Working tree and `git diff --check main...HEAD` clean before reporting. `git merge-tree --write-tree main HEAD` exited 0 against `9d91bb54bcc015b7169211b017c0452437824fa8`, tree `fa89508d8dc0d07076060dedcad025590ed241a0`. Projected runs loaded the tree's `ivn` and `slicer/ImplantVN/ImplantVNLib` Python sources from a Git archive in memory. No checkout or merge.
- Both runtimes passed Python 3.9 AST parsing of all three changed Python files, `scripts/check_portability.py ivn slicer scripts` (0 violations), `scripts/check_windows_readiness.py ivn slicer scripts` (276 files, 0 findings) and `scripts/check_wp_gate.py --wp V2-159 --base main` (OK). Verified PythonSlicer Git discovery of all four files with CommandLineTools Git first on PATH.
- Target `tests/test_v2_159_bar_framework_stiffness_and_passivity_qc.py` (T). Branch imports resolved to this worktree's `ivn/__init__.py` and `slicer/ImplantVN/ImplantVNLib/__init__.py`. PythonSlicer used cached pytest 8.4.2 wheels via `sys.path`, no installation. Projected pytest ran in-process.

| Runtime | Branch | Projected merge | Skips |
|---|---|---|---|
| .venv 3.14.6, pytest 9.2.0, branch `-q -n 1` | 32 passed | 28 passed, 4 failed | 0 |
| Headless PythonSlicer 3.9.10 | 32 passed | 28 passed, 4 failed | 0 |

**Verification tier** — Synthetic tests and local macOS headless smoke only. Both `real_lower` and `real_upper` used `get_real_bundle` and `estimated_view_pose` to place a synthetic bar (T:546–558). Both passed branch diagnostics and reached the projected graph failure at T:569 after core PASS. No measured bar fit, GUI, Windows workstation or clinical validation. `LANG=LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1`, both `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` set to `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`.

## Reproductions

Line references use C for `ivn/bar_framework_qc.py` and S for `slicer/ImplantVN/ImplantVNLib/logic/bar_framework_step.py`. Run snippets in T's namespace with these helpers. All findings reproduced on both interpreters.

```python
def Q(c=_allon4_copings(), s=_allon4_segments(), **kw):
    return evaluate_bar_framework_qc(_ti6al4v(), c, s, thresholds=_default_thresholds(), **kw)
D = bar_framework_diagnostics
q = Q()
```

### P1-1 · Valid projected graphs rejected, forged legacy graphs accepted

S:145–172,541 reads a plain `log` list from the instance. Main #134 V2-138 `ivn/review.py:88–93,237–245,261–266` exposes a property backed by an owner-bound `_AuditLogList`. The eight fields are `a`, `_events`, `_log_entries`, `_artifact_specs`, `_chain_bindings`, `_retired_decision_seals`, `_version_bump_ns`, `_graph_nonce`.

```python
g = ReviewGraph()
D(q, review_graph=g)  # BarFrameworkStepError, missing required attributes
# Separately
g = ReviewGraph()
vars(g).clear()
vars(g).update(a={}, log=[])
D(q, review_graph=g)  # attached=True, mutated=False
```

With a fresh graph per probe, inserting `vars(g)["log"] = []` also bypassed each of these changes individually — plain list or another graph's log in `_log_entries`, deleted or replaced `ReviewGraph.log`, and `_AuditLogList._owner = property(lambda self: None)`. Without that extra key all failed at S:154, including the valid control. String-subclass keys in `vars(g)` or `g.a`, graph subclasses and artifact subclasses were rejected even with the extra key. Check the exact schema, original descriptor and raw owner identity before reading counts.

### P1-2 · Two projected tests fail before exercising their assertions

T:380 constructs `BarSpanSegmentSpec("SEG\uff11", (10,0,0), (20,0,0), True, 4., 5., 100.)`. T:427 calls the equivalent of `Q(case_id="BAR-ALLON\uff14")`. Both raise `BarFrameworkQCError: FORBIDDEN_UNICODE_CATEGORY` at C:125 via C:406,840 and main `ivn/phi_f06_guard.py:1114–1119`. The exception contexts start at T:381,428. The latter failure also masks T:456. Assert rejection at construction and test duplicate detection separately with permitted spelling variants. Preserve the stricter guard.

### P1-3 · Unsupported spans can be relabeled to turn FAIL into PASS

C:285–290,850–881,897–902 and S:274–283,335–364 trust `is_cantilever` without matching endpoints to coping platforms. A free end gains a fictitious second support.

```python
s = _allon4_segments(cant_len=15.)
Q(s=s).status  # FAIL
z = Q(s=tuple(replace(i, is_cantilever=False) for i in s))
z.validate()
D(z)["status"]  # PASS
```

Same coordinates, peak stress 180 → 22.5 MPa and deflection 49.090909 → 0.767045 µm. `Q(_allon4_copings()[:1], _allon4_segments()[2:3])` also passes with neither fixed endpoint supported. Validate support incidence and connectivity independently in both paths.

### P1-4 · Degenerate layouts pass and cantilever-to-AP ratio is absent

C:444–454,604–630,850–864 and S:251–291,454–470 have no support polygon or AP ratio check. `D(Q(tuple(replace(i, platform_lps=(0.,0.,0.)) for i in _allon4_copings())))["status"]` is PASS. Even with endpoints matched, flattening the arch to a line passes.

```python
for h in (4., 1., 0.):
    def f(p): return (p[0], p[1]*h/4., p[2])
    c = tuple(replace(i, platform_lps=f(i.platform_lps)) for i in _allon4_copings())
    s = tuple(replace(i, start_lps=f(i.start_lps),
                      end_lps=(i.start_lps[0], -10., 0.) if i.is_cantilever else f(i.end_lps))
              for i in _allon4_segments())
    assert Q(c,s).status == D(Q(c,s))["status"] == "PASS"
```

Independent control with main `ivn/ap_spread_qc.py:1041–1050`, same platforms and free ends, lower jaw, +Z occlusal, +Y anterior, synthetic `ApSpreadThresholds(0.1,3.,12.,1.,45.,1.)` returned ratios 2.5, 10, undefined and PASS, FAIL, FAIL respectively. Require valid support geometry and explicit caller-supplied AP criteria before claiming full-arch PASS.

### P1-5 · F06 identifiers echoed in diagnostics marked PHI-free

C:121–125,840 and S:189–200,262–263,323–324,536–539,579–607 delegate to the shared guard. For `x="sitehu"` and `x="sitehu_850"`, `D(Q(case_id=x), case_tag=x)` echoes both fields with `phi_free=True` on both trees. Material, site and segment fields also echoed these strings, including during replay with `validate` disabled. Main `ivn/phi_f06_guard.py:588–593,1092–1106` rejects `SITEHU` but misses lowercase embedded HU. Correct centrally and retain Vietnamese positive controls.

Branch also allowed `x.a.m_850`, `R46Xam850` and `0x0010|0x0020`. Projected main rejected all three without echo in material, site, segment, case ID and case tag probes.

### P1-6 · Positive inputs underflow into zero-valued PASS or unhandled division

C:414–416,271–298,568–573 and S:343–383. `z = Q(s=_allon4_segments(load_n=5e-324))` returns PASS with both `max_bending_stress_ratio` and `max_tip_deflection_um` equal to zero. `D(z)` also passes. `Q(s=_allon4_segments(height=1e-120))` raises raw `ZeroDivisionError` at C:283. With `BarFrameworkQC.validate=lambda self: None`, setting `q.segment_results[0].spec.height_mm` to the same value via `object.__setattr__` and calling `D(q)` raises at S:356. Check positive finite denominators and derived metrics, returning domain errors on arithmetic loss.

### P2-1 · Core validation can accept a forged boundary verdict

C:528–530,758,800–812 applies metric tolerance before classifying from stored coping results. The 50 µm fixture permits 50.00000005 µm after boundary tolerance. A second tolerance changes the verdict.

```python
z = Q(c=_allon4_copings(gap_um=50.00000008))  # FAIL
for i in z.coping_results:
    object.__setattr__(i, "sheffield_passive_gap_um", 50.00000004)
for k,v in dict(max_sheffield_gap_um=50.00000004, passed=True, status="PASS", failure_reasons=()).items():
    object.__setattr__(z, k, v)
z.validate()  # accepted
```

S:282–291,423,465–466,480–481 correctly rejects this forgery. Classify from the persisted specifications in core as well.

## Controls

- Rectangular 4 × 5 mm, 10 mm cantilever, 200 N, 110 GPa gave the analytical 20 mm² area, 16.666667 mm³ section modulus, 120 MPa and 14.545455 µm. Ellipse gave 203.718327 MPa and 24.693131 µm. Wall 1.2 mm and supplied Sheffield gap 30 µm matched. Gap is an input, with no independent fit measurement. All eight clinical limits are mandatory.
- T:108–145, seeds 0–15, reversed input order, translations `(d,-d,d)` for 1000, 3000 and 5000 mm preserved PASS. Worst absolute errors across runtimes were below 8.1e-13 mm span, 3.5e-12 µm deflection and 9.7e-12 MPa stress.
- Missing thresholds, None, NaN, ±Inf, oversized values and degenerate spans rejected. Ordinary forged aggregates, status, wall, gap and beam metrics rejected, including independent diagnostics with class validators disabled. Verified `ESTIMATED`, `draft_ai`, `requires_doctor_confirmation=True`, `phi_free=True` and `json.dumps(..., allow_nan=False)` round-trip on valid outputs.
