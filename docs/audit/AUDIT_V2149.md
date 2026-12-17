VERDICT: FAIL
Audited Commit SHA: 09a5e69e
P0: 2 | P1: 9 | P2: 1 | P3: 0

# AUDIT-V2149 — Surgical guide print support and orientation QC

**Hold merge.** The projected suite has two failures. Disconnected supports and an unsampled overhang can also produce PASS on both trees.

## Verification

- `HEAD == team/V2-149 == 09a5e69ecd5a30c1f7577a99164a0d8c71db15ad`. Four additions since `8d2f6fbb`, zero contract edits. Working tree and `git diff --check main...HEAD` clean before reporting.
- `git merge-tree --write-tree main HEAD` succeeded against `main@9d91bb54bcc015b7169211b017c0452437824fa8`, tree `c51e20b9b578861ed41567a7f4ed728f66819b4a`. Loaded projected `ivn` and `ImplantVNLib` modules from Git objects in memory. No checkout or merge.
- Both runtimes on HEAD passed Python 3.9 AST parsing (3/3), `scripts/check_portability.py ivn slicer scripts` (0), `scripts/check_windows_readiness.py ivn slicer scripts` (276 files, 0 findings) and `scripts/check_wp_gate.py --wp V2-149 --base main`. Used CommandLineTools Git directly for PythonSlicer after the Rosetta xcrun launcher failed.

| Targeted pytest, zero skips | HEAD | Projected | Local demo tests on each tree |
|---|---|---|---|
| .venv 3.14.6, HEAD `-n 1` | 14 passed | 12 passed, 2 failed | lower and upper passed |
| Headless PythonSlicer 3.9.10 | 14 passed | 12 passed, 2 failed | lower and upper passed |

Both resolved `ivn` in `AUDIT-V2149/ivn/__init__.py`. PythonSlicer used pytest 8.3.5 directly from cached wheels without installation. Used `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` with `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` both set to `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`.

**Tier** — synthetic geometry and local headless smoke only. T:923–1001 loads `real_lower` and `real_upper` and uses each tooth median to position a synthetic 45° slab. Both exercised the 5 mm standoff and 1000 mm transform. T:983 omits the graph. This gives no evidence for an actual fitted guide, attached graph on demo cases, printer calibration or clinical validation.

## Reproduction conventions

- Q = `ivn/guide_print_support_qc.py`, S = `slicer/ImplantVN/ImplantVNLib/logic/guide_print_support_step.py`, T = `tests/test_v2_149_guide_print_support_and_orientation_qc.py`.
- Start with T:111–161 `_make_tilted_45_passing_fixture()` and the evaluator call at T:803–806. Call the result `q` and S:231 `guide_print_support_diagnostics` as `D`. Each probe starts fresh. Findings reproduced on both runtimes, on both trees unless marked projected.
- Box probes use T:50–78 `_make_box((0,0,5),(10,2,9))`, intaglio faces 2–3, no sleeves, fixture build frame and `GuidePrintSupportThresholds(45,5,0,0,3,0,30)`. Pins have distinct clean IDs, base z=0, tip z=5, radius 0.3 mm, fixed XY at (0,0) and (9,0) unless overridden.

## Blocking findings

**P0-1 — Valid review graphs rejected and malformed graphs accepted (projected).** S:140–158,245, T:888–891, main `ivn/review.py`:88–93,236–243,261–266. `D(q, review_graph=ReviewGraph())` raises `MALFORMED_CONTAINERS` in test_12. The exact-list check rejects the canonical property-backed `_AuditLogList`. The eight instance fields are `a, _events, _log_entries, _artifact_specs, _chain_bindings, _retired_decision_seals, _version_bump_ns, _graph_nonce`.

| Projected graph probe | Observed |
|---|---|
| Set `g._log_entries=[]` | PASS, attached |
| Same plus `g.a[EvilStr("foo")]=object()` or rebuild `g.__dict__` with `EvilStr` keys, where `EvilStr` subclasses str | PASS |
| Replace `ReviewGraph.log` with `property(lambda g: [])` | PASS |
| `g=ReviewGraph.__new__(ReviewGraph)` then `vars(g).update(a={}, log=[])` | Rejected with property intact, PASS after deleting class property |
| Foreign graph's log, overridden `_AuditLogList._owner` property, or replacement property returning `g._log_entries` | Same rejection as valid graph, no owner or descriptor check |
| Graph subclass | Rejected |

**P0-2 — Floating pins count as support.** Q:1640–1674,1843–1849,1866–1890. Replace all fixture pins with `SupportPinSpec("pin",(2,0,3),(2,0,0),0.3)`. The lowest ridge is at z=5, leaving 1.7 mm of air. One island, zero unsupported, PASS. Tip/base heights (5,3) and (5,−100) also pass. Adding a pin at (300,300) beside a valid pin still reports envelope fit. The spacing test substitutes for contact and only guide vertices enter the envelope.

**P1-1 — Fixture fails construction (projected).** T:787–792, Q:145–155,503, main `ivn/phi_f06_guard.py`:1112–1119. Constructing `SupportPinSpec("SUP-\uff11",(6,0,5),(6,0,0),0.3)` raises `FORBIDDEN_UNICODE_CATEGORY` before test_10 enters the expected duplicate-ID exception block. Preserve the stricter guard.

**P1-2 — Overhang undersampling flips the verdict under rigid motion.** Q:1686–1719,733–736. Change the box high corner to (9.6,7.2,9), spacing to 4.8 and pin XY to (0,3.6), (6.5,3.6), (9.6,3.6). At (3.25,0,5) the nearest tip is exactly 4.85 mm away. Reported maximum is 4.610249, PASS. Co-transform vertices, pins, origin and up with T:87–108 `_se3_1000(0)` and translation multipliers 1 and 5. Both give 4.816638, FAIL. Rounding around `ceil(12/1.2)` changes the lattice. Seeds 0–15 produced 5/16 and 6/16 flips at 1000 mm (.venv and Slicer), 9/16 each at 5000 mm.

**P1-3 — Contact and negative clearance pass.** Q:141–142,712–721, S:205–210. Use box intaglio [0,1], cylinder `SleeveKeepoutSpec("s",(0,0,5),(0,0,9),1,0)`, pins of radius 0.25. End both tips at z=4.75 for exact contact or 4.7500000005 for slight penetration. Both clearances are respectively 0 or −5e−10 mm and both verdicts PASS. At z=5 both are −0.25 and FAIL. Zero requested margin still needs a separate exclusion check.

**P1-4 — Pins can change after validation.** Q:1777–1791,1866–1881. Use box intaglio [0,1] and cylinder from (0,0,4) to (0,0,9), radius 1, margin 0. Ordinary pins FAIL with −0.3/−1.3 mm. Supply a generator that executes the following loop. The same tips now PASS with +2/+1 mm because the evaluator rereads mutable references.

```python
for pin in pins:
    yield pin
    object.__setattr__(pin, "tip_radius_mm", -2.0)
```

**P1-5 — No cupping check.** Q:81–90,1510–1534,1901–1930. Build four CCW square rings with (XY low, XY high, z) of (0,10,5), (0,10,10), (2,8,10), (2,8,6). Bridge consecutive rings with outward triangles and cap the first downward and last upward. Mark the inner floor as intaglio. Use one pin at (5,5), spacing 8, intaglio minimum 0.5. The unvented 6×6×4 mm recess opening along +Z yields PASS, spacing 7.071068, clearance 0.7. There is no trapped-volume, drainage or unknown result. This probe establishes missing detection, without predicting physical suction force.

**P1-6 — Impossible aggregate accepted independently.** Q:820–824,885–918, S:328–330,375–406. `dataclasses.replace(q, n_support_pins=0, min_intaglio_support_clearance_mm=None, min_sleeve_bore_support_clearance_mm=None, max_support_strut_angle_deg=None)` retains one raised island, zero unsupported and PASS. Both `validate()` and D accept it, including D with class validation patched to a no-op. Re-evaluating with no pins gives `UNSUPPORTED_PRINT_ISLAND`.

**P1-7 — Missing mesh data treated as present.** Q:288–297,326–329,343–346,366–371. Wrap fixture vertices, faces or intaglio indices individually in `np.ma.array(value, mask=True)`. All three return PASS. `np.asarray` discards the mask and uses hidden values.

**P1-8 — Lowercase F06 bypass persists.** Q:145–155,1749, S:82–92,244,263,428–440,481–485, main guard:589–593,1095–1106. Set both case ID and tag to each of `sitehu`, `sitehu850`, `sitehu_850`. D echoes each with `phi_free=True`. Uppercase `SITEHU` is blocked. HEAD also accepts `x.a.m_850`, `R46Xam850` and `0x0010|0x0020` in case ID, tag, pin and sleeve ID. Projection rejects those three with zero echo in all four positions.

**P1-9 — Untrusted exception text forwarded.** Q:827–830, S:257–261. Set `q.evidence_tier` via `object.__setattr__` to a str subclass containing `x.a.m_850` whose `__ne__` raises `ValueError(str(self))`. Core compares before checking exact type. Both validation and D expose the token. A patched validator raising that error also leaks it through S. With validation disabled the independent type check rejects it cleanly.

## Additional finding and controls

**P2-1 — Feasible plate yaw rejected.** Q:694–703,1186–1221, S:190–196. Box high corner (10,1,9), build volume (8,8,20), pins of radius 0.25 at x=1,5,9 and y=0.5. Only `BUILD_ENVELOPE_EXCEEDED` fires. The minimum-area rectangle is 10×1, yet 45° yaw gives 7.778×7.778. The API provides only build up, with no fixed yaw.

Controls passed for degenerate, open, non-manifold and inverted meshes, ordinary shaft/tip intrusions, 31 None/nonfinite/extreme input probes and strut angles 29.99°/30°/30.01° against 30° (PASS/PASS/FAIL). All seven process thresholds are mandatory (Q:535–545). Normal payloads carried `ESTIMATED`, `draft_ai`, `requires_doctor_confirmation=True`, `printer_calibration_verified=False`, `phi_free=True` and serialized with `allow_nan=False`. Both validation paths rejected ten individual metric, status and governance corruptions, including with core validation disabled for diagnostics.
