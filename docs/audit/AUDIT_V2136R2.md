VERDICT: PASS
Audited Commit SHA: 767085b2
P0: 0 | P1: 0 | P2: 0 | P3: 1

# AUDIT-V2136R2 · V2-136 R3 Cross-Ecosystem Delta Sign-Off (Carbon High)

All 3 `AUDIT_V2136R` findings (`2 P1, 1 P2`) on `e9037906` are closed on `767085b2` across both `.venv 3.14.6` and headless `PythonSlicer 3.9.10`, on `HEAD` and against the in-memory projected merge tree with `main` (`e61d044d` -> tree `768a6ec6`). Ready for Technical Lead merge review.

## Scope & Git Hygiene
- `HEAD == team/V2-136 == 767085b2b9f5a1e1ac550e0ed001e270615a4154`; R3 delta `2612687d..767085b2` touches only the 4 allowed V2-136 files (`+173/-48`); branch diff `main...HEAD` has only the 4 V2-136 files + `docs/audit/AUDIT_V2136{,R}.md`.
- `0` edits in `tests/contracts/`, clean `git diff --check`, conflict-free `git merge-tree --write-tree main HEAD` (`768a6ec6d8ae0beb830fcd8b5faaec50c1d3429f`).
- Worktree-local `ivn` and `ImplantVNLib` imports verified on both runtimes; `AST_39_OK 3`; `check_portability.py` (`0 violations`); `check_windows_readiness.py` (`272 files, 0 findings`); `check_wp_gate.py --wp V2-136 --base main` (`OK`).

## Independent Replay of `AUDIT_V2136R` Findings & Adversarial Probes (Both Runtimes + Projected `main` Merge Tree)
- **P1-1 CLOSED (`ivn/zygomatic_anchorage_qc.py:2178-2402`, `zygomatic_anchorage_step.py:449-663`):**
  - Replayed `A=(0,0,0)` along `(0,0,1)`, `B=(-2 cos a, 2, 45 + 2 sin a + gap)` along `(sin a, 0, cos a)` (`L=45, d=4, pair_min=0`) under `_random_se3(2690, t_norm=1000.0)` + 30 extra poses (`seeds 3000..3029`) × `a in {1°, 5°, 15°}` × `gap in {0.0, 0.01 mm}` × orders `(A,B)` and `(B,A)` (`372/372` per runtime on `HEAD` and projected merge tree): `0.0 mm` returns `FAIL, 0.0 mm, collision=True, INTER_ZYGOMATIC_COLLISION` in **both** orders in core and diagnostics; `+0.01 mm` returns `PASS, collision=False` with max error `<= 1.25e-13 mm`.
  - Adversarial oblique 4th-order rim-to-wall & rotated rim-to-rim sweep (`n=(0, cos psi, sin psi)` skew to `u1, u2, u1×u2`; `10,152` evaluations across `psi in [1e-4°, 89.99°]`, `alpha in [1e-5°, 89.99°]`, `L in {45,55,65}`, `r in {1.5,2.0,2.5}`, `SE(3) 1000 mm`): `0` false passes at `0.0 mm`, `0` false collisions at `>= 5e-6 mm` (including `+0.01 mm`), `0` core-vs-mirror mismatches.
- **P1-2 CLOSED (`zygomatic_anchorage_step.py:70-74,168-198`):**
  - Against `main`'s `ivn/review.py` (`#134 V2-138`, 8 fields, `_AuditLogList`, `@property log`) and `workflow_gate.build_review_graph('mandible'/'maxilla')` (13 artifacts, 13 log entries), `_validate_review_graph_strict` and `zygomatic_anchorage_diagnostics` pass with `0` mutation (`deepcopy(vars(rg))` unchanged).
  - Tamper probes on `main` graphs still fail closed: `ReviewGraph` subclass (`INVALID_REVIEW_GRAPH_TYPE`), replaced/forged descriptors on `log` or data fields (`INVALID_REVIEW_GRAPH_DESCRIPTOR`), extra/missing `__dict__` fields (`INVALID_REVIEW_GRAPH_DICT_FIELDS`), `EvilStr` keys (`INVALID_REVIEW_GRAPH_DICT_KEYS`), and `_AuditLogList`/`list` subclasses (`INVALID_REVIEW_GRAPH_STATE`).
- **P2-1 CLOSED (`test_v2_136_zygomatic_and_pterygoid_anchorage_qc.py:1601-1644`):**
  - Under `main`'s `ivn/phi_f06_guard.py`, `ZygomaticImplantSpec("ZYG_\uff11", ...)` fails closed at construction with exact `site_id: FORBIDDEN_UNICODE_CATEGORY` (`0` echo); all 6 remaining NFKC confusable pairs still fail closed with `DUPLICATE_SITE_ID` / `DUPLICATE_PAIR_SITE_ID` / `ZygomaticAnchorageStepError`, and all 9 prior `AUDIT_V2136` fixes remain intact.

## Non-Blocking Advisory Note (`1 P3`)
- **P3-1 (`ivn/zygomatic_anchorage_qc.py:2400-2402`, `zygomatic_anchorage_step.py:661-663`):** When 256-step first-order polishing stalls on an oblique 4th-order rim-to-lateral-wall grazing tangency (`p1=(0,0,0), u1=(0,0,1), L=45, r=2`; `n=(0, cos 30°, sin 30°)`; `u2=(cos 1°, -sin 1° sin 30°, sin 1° cos 30°)`; `p2=(0,2,45)+(2+gap)n-22.5 u2`), returning `min(best_lb, best_dist)` is strictly fail-closed (`best_lb <= d_true`) and identical between core and mirror, but asymmetric between orders at sub-nanometer / boundary-ULP scales: at `gap=1e-6 mm` (`1 nm`), `(A,B)` returns `(9.824e-7, False)` while `(B,A)` stalls at `best_lb=0` and returns `(0.0, True)`; at `gap=0.01 mm` (`alpha=5°`), `(A,B)` returns `0.00999999999927` vs `(B,A)` `0.00999998972659` (`1.03e-8 mm` conservative underestimate; `< 9.2e-12 mm` for `gap >= 0.1 mm`). Symmetrizing `(A,B)`/`(B,A)` or adding a 1D rim-angle polish would restore sub-picometer permutation symmetry everywhere.

## Test Suites & Verification Tier
- **`.venv` Python `3.14.6`:** `pytest -q -n 1 --tb=short -rs tests/test_v2_136_zygomatic_and_pterygoid_anchorage_qc.py` -> **`61 passed, 0 skipped in 17.72s`** on `HEAD`; in-memory projected merge tree (`768a6ec6`) -> **`61 passed, 0 skipped in 18.22s`**.
- **Headless `PythonSlicer 3.9.10` (`numpy 1.26.4`):** Full 61-item parametrized suite (`0` packages installed; executed via sandboxed in-memory Python 3.9 runner because `/Users/dinhphuhuy/.local` `pytest 8.4.2` lies outside the sandbox read whitelist and external sandbox-bypass reviewer login was offline) -> **`61 passed, 0 skipped in 48.72s`** on `HEAD`; in-memory projected merge tree (`768a6ec6`) -> **`61 passed, 0 skipped in 114.46s`**.
- **Local BlueSky real bundles (`UTF-8` locale, both runtimes):** `real_lower` (`maxilla_skull`, 184 hull faces: `eng=51.4840 mm`, `orb=6.0000 mm`, `pair=16.0000 mm`, `PASS`; `+7 mm` drill overextend `FAIL`; `SE(3) 1000 mm` error `8.53e-14 mm`) and `real_upper` (`maxilla_skull`, 218 hull faces: `eng=61.6722 mm`, `orb=6.0000 mm`, `pair=16.0000 mm`, `PASS`; `+7 mm` drill overextend `FAIL`; `SE(3) 1000 mm` error `5.68e-14 mm`), `ReviewGraph` immutable.
- **Verification tier:** Headless dual-runtime synthetic analytical/adversarial checks + local `real_lower`/`real_upper` sampled CBCT-mask convex-hull module smoke (`ESTIMATED` / `draft_ai`). No Slicer GUI workflow, Windows workstation check, or clinical validation.
