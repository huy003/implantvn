VERDICT: FAIL
Audited Commit SHA: ed2f5796
P0: 0 | P1: 2 | P2: 0 | P3: 0

# AUDIT-V2147R2 · V2-147 R3 Cross-Ecosystem Delta Sign-Off (Carbon High)

**Hold sign-off.** All 7 `AUDIT_V2147R` findings (`4 P1 + 3 P2`) are closed on `ed2f5796` across `.venv 3.14.6` and headless `PythonSlicer 3.9.10` (both `HEAD` and in-memory projected `main`). Two blocking `P1` issues remain: an unorthogonalized `1/npp` cancellation in `_cyl_support_tuple` + flat-face GJK duality stall that causes rigid-motion and cross-runtime verdict flips, and incomplete `#134 V2-138` `ReviewGraph` hardening in `gbr_tenting_step.py`.

## Scope, Git Hygiene & Verification Tier
- `HEAD == team/V2-147 == ed2f5796c16ea242ce7314920b99c18ada550c37`; `0` edits in `tests/contracts/`; clean `git diff --check`; clean `git merge-tree --write-tree main HEAD` (`206cb9d4` at `main=1a0cc9da`, `42eede71` at `main=3ea6517f`).
- Worktree-local `ivn`, `ivn.gbr_tenting_qc`, and `ImplantVNLib.logic.gbr_tenting_step` imports verified under `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2147` with `LANG=LC_ALL=en_US.UTF-8 PYTHONUTF8=1` and `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`.
- **`.venv` Python `3.14.6`** (NumPy `2.5.5`, pytest `9.2.0`, `-q -n 1`): **`92 passed, 0 skipped`** in `40.60s` (`HEAD`) and `89.84s` (projected `main` `3ea6517f`).
- **Headless `PythonSlicer 3.9.10`** (NumPy `1.26.4`, stdlib in-memory harness, zero package installs): **`92 passed, 0 skipped`** in `72.92s` (`HEAD`) and `208.82s` (projected `main` `3ea6517f`), exercising segmented `real_lower` and `real_upper` masks and mask-derived obstacles.
- Both runtimes passed `ast.parse(feature_version=(3, 9))` (`3/3` files), `scripts/check_portability.py ivn slicer scripts` (`0` violations), `scripts/check_windows_readiness.py ivn slicer scripts` (`276` files, `0` findings, advisory), and `scripts/check_wp_gate.py --wp V2-147 --base main` (`OK`).
- **Verification tier:** synthetic analytical probes + local macOS headless `PythonSlicer` smoke on anonymized BlueSky demo bundles (`real_lower`, `real_upper`) (`ESTIMATED`, `draft_ai`). No Slicer GUI, Windows workstation, full-repo suite, or clinical validation.

## Replay of All 7 `AUDIT_V2147R` Findings & `main` Guard Compatibility (Closed on Both Runtimes + Projected `main`)
- **P1-R1:** `join(B, box(-1, xm, 1, 2, -1, 1))` with `xm in {4e-7, 1e-7, 1e-8, 0.0}` flags `occluded_by_bone=True` / `FAIL` across identity + seeds `1..20` (`xm=-1e-7` -> `PASS`).
- **P1-R2:** Forged purchase `4.5000000003` vs true `4.5` against `4.5000000047` is rejected by `f.validate()` and `diag(f)` (with and without explicit mesh, including when `GbrTentingQC.validate` is monkeypatched to a no-op).
- **P1-R3:** Oblique barrel-rim tangency `A, B` (`head_r=0.75`, `n=(cos 1.3, 0, sin 1.3)`) returns `PASS` across identity + seeds `1..20` (`max |clearance| <= 7.34e-14 mm`).
- **P1-R4:** Sloped head disks `(pair(8,(-4,4),y=4)[0], pair(6,(-4,4),y=2)[1])` at `DT1 (0,0,0) 3.2` measure `3.375 mm` (`PASS`) across identity + seeds `1..20` (`<= 3.82e-14 mm` drift).
- **P2-R1 / P2-R2 / P2-R3:** `(-9e7, 2.2e7)` oblique obstacle gives `0.2 mm` (`FAIL`) with/without subdivision or reversal; Gabriel `Z=4+3e-11` gives `8.0 mm` (`FAIL`) and `Z=4.0` gives `5.656854249 mm` (`PASS`) across identity + seeds `1..50`; `pair(203+1.5e-9)` on `200 mm` box gives `1.5e-9 mm` excess (`FAIL`) across identity + seeds `1..20`.
- **Projected `main` `ivn/phi_f06_guard.py`:** `TentingScrewSpec("S\uff11", ...)` fails closed zero-echo (`FORBIDDEN_UNICODE_CATEGORY`) with `0` test-setup crashes across all `92` tests.

## Open Blocking Findings (Reproduced on Both Runtimes & Projected `main`)

### P1-1 · `_cyl_support_tuple` axial cancellation & flat-face GJK stall flip verdicts across SE(3) and runtimes
`ivn/gbr_tenting_qc.py:1794-1815, 2017-2049, 2302-2314`. `_cyl_support_tuple` computes `dp = d - (d·u)u` in one pass without re-orthogonalization; when `1e-14 * dn < npp <= 1e-12 * dn` (probed near flat end-cap/head-disk normals), `sc = radius / npp` amplifies `O(1e-16)` axial roundoff to `~0.015 * radius` (`0.011–0.022 mm`) **outside** the cylinder/disk, while non-smooth flat-face GJK/AP fails to close the `1e-12` support-plane gap:
```python
# Repro 1 (shaft-to-shaft PASS <-> FAIL & 3.14.6 vs 3.9.10 divergence; true gap == 0.050000000000 mm):
B2 = box(-12, 5, -12, 0, -6, 6); a = math.radians(25.0); u2 = (-math.cos(a), math.sin(a), 0.0)
tip2 = (0.3 - 0.75 * math.sin(a), -4.55 - 0.75 * math.cos(a), 0.0)
s1 = S("S1", (0.0, 2.0, 0.0), (0.0, -1.0, 0.0), 6.5, 0.75, 0.75, 2.0)          # all Y >= -4.50
s2 = S("S2", (tip2[0]-8*u2[0], tip2[1]-8*u2[1], 0.0), u2, 8.0, 0.75, 0.75, 2.5) # all Y <= -4.55
# With min_inter_screw_clearance_mm=0.04995, max_inter_screw_span_mm=15.0:
#   identity & seed 1 -> 0.050000000000 PASS on both; seed 11 -> 0.049024175044 FAIL (3.14.6) & 0.049883145710 FAIL (3.9.10).
# With min_inter_screw_clearance_mm=0.0495 at seed 11 -> 3.14.6 FAILS while 3.9.10 PASSES.
# Repro 2 (valid non-colliding 10 deg tilted 1.5 mm head disks on B, true head gap 1e-4 mm, shaft gap 1.644 mm):
s1a = S("S1", (0.0, 3.0, 0.0), (0.0, -1.0, 0.0), 7.5, 0.6, 1.5, 3.0)
s2a = S("S2", (1.35+1.5*math.cos(math.radians(10)), 3.0001+1.5*math.sin(math.radians(10)), 0.0),
        (math.sin(math.radians(10)), -math.cos(math.radians(10)), 0.0), 8.0, 0.6, 1.5, 3.3)
# 3.14.6 PASSES at seeds 1,3,9 but RAISES GbrTentingQCError("INTER_SCREW_CLEARANCE_UNRESOLVED") at identity & seed 2;
# 3.9.10 PASSES at identity & seeds 1,2 but RAISES INTER_SCREW_CLEARANCE_UNRESOLVED at seed 27.
```
Re-orthogonalize `dp` (`dp -= (dp·u)u` twice before `npp`) and resolve disk-to-cylinder / disk-to-disk contact with a certified 1D rim-angle solver (as in `V2-167`).

### P1-2 · `_inspect_review_graph_readonly` misses `#134 V2-138` 8-field, descriptor, owner & `EvilStr` checks
`slicer/ImplantVN/ImplantVNLib/logic/gbr_tenting_step.py:55-58, 214-232`. Against `main`'s 8-field `ReviewGraph` (`a`, `_events`, `_log_entries`, `_artifact_specs`, `_chain_bindings`, `_retired_decision_seals`, `_version_bump_ns`, `_graph_nonce`, `@property log`, `_AuditLogList`), `_inspect_review_graph_readonly` rejects legacy `{a, log}`, plain `list`, deleted `_log_entries`, and subclasses, **but accepts** on both runtimes:
1. Truncated/extra `__dict__` layouts: 2-key `rg = ReviewGraph.__new__(ReviewGraph); rg.__dict__.update({"a": {}, "_log_entries": _AuditLogList(rg)})`, 7-field (`del rg._events`), and 9-field (`rg.extra = "PatientName=SecretJohn"`).
2. Replaced/shadowed `log` & descriptors: `rg.__dict__["log"] = []`, foreign `rg._log_entries = _AuditLogList(ReviewGraph())` (`_owner is not rg`), replaced `ReviewGraph.log`, and data-descriptor shadowing on `ReviewGraph.a` (invoked by `object.__getattribute__(rg, "a")`, mutating `rg.log` while reporting `review_graph_mutated=False`).
3. `EvilStr` keys in `rg.__dict__` (invoking `EvilStr.__eq__` to mutate `rg.log` during `object.__getattribute__(rg, "a")`) and in `rg.a`.
Verify MRO descriptor integrity, exact `dict` `__dict__` with exact `type(k) is str` keys matching the canonical 8-field set (and exact `str` keys in `rg.a`), and `log_entries._owner is review_graph`.
