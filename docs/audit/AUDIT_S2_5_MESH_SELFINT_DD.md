# AUDIT S2-5 — Vectorized Stage-B Double-Double filter in `ivn/mesh_selfint.py:_near_coplanar_shared`

- **Audited SHA:** `ce440294c057161aba23b3553cb48b0b9cd6d445` (`team/S2-5-MESH-SELFINT-DD`, author Gemini 4 Neon High)
- **Base `main`:** `24e12949`
- **Auditor:** `Claude Opus 5.5 High · gpro2` (independent, cross-vendor Step-5 audit; read-only, no code edits, no commit)
- **Date:** 2026-12-19
- **References:** `s2_5_mesh_selfint_carbon_spec.md`, `s2_5_mesh_selfint_opus_review.md` (R1–R4, §4)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 4**

I found no false-accept or false-reject path. Every Stage-B verdict is either certified equal to the result of
`_exact_tip_near_plane`, or the row falls through to that same `Fraction` routine. So `_near_coplanar_shared` is
bit-identical to the pre-S2-5 exact semantics for every float64 input, and it raises `OverflowError` at `finfo.max`
exactly as before. R1–R4 are all implemented.

---

## 1. Findings

| ID | Sev | Location | Finding |
|---|---|---|---|
| F1 | P3 | `ivn/mesh_selfint.py:1507` | `assert _SHARED_COPLANAR_ULPS == 4.0` guards the exactness of `lim_* = 4.0 * sens_*` (power-of-two scaling, §3.3). `python -O` strips this assert. If someone later sets the constant to a non-power of two, the ×C step would round and could break the enclosure without any error being raised. Suggest a module-level `if _SHARED_COPLANAR_ULPS != 4.0: raise RuntimeError(...)`, or rounding outward (`lim_hi` ×(1+eps), `lim_lo` ×(1−eps)). This is latent: the current value is 4.0. |
| F2 | P3 | `tests/test_s2_5_mesh_selfint_near_coplanar_dd.py:612-638` | `test_06` checks chunk-size invariance only against the default chunk size, not against the exact oracle `_exact_near_coplanar_shared_ref`. The oracle comparison is covered elsewhere (tests 01–04, and my probe P8 compared to the exact reference at chunk sizes 1/7/256). This is a coverage nit. |
| F3 | P3 | `tests/test_s2_5_mesh_selfint_near_coplanar_dd.py:743-930` | `test_07` covers `real_lower` only through raw/closed-IOS `self_intersections`, plus a VTK-gated 0.38 mm preview. It does not measure the spec §4.2 claim that `real_lower` 0.23 mm Package `build_dt` drops from 276 s to about 20 s. The commit message claims "1.53M → 0 exact fallbacks, >16x faster", but the test asserts `< 50` fallbacks and records no timing threshold. My `.venv` run confirms 0 fallbacks over 1.55M tips on the closed-IOS path (§2.4). The end-to-end 0.23 mm Package `build_dt` speedup must still come from the Lead's post-merge `PythonSlicer` `REAL_CASES:` evidence (`record_evidence.py`), not from the commit text. |
| F4 | P3 | `ivn/mesh_selfint.py:1677` | The new nonzero-normal certificate `gn & (|nh|_inf > en)` uses `|n*_j − (nh_j+nl_j)| ≤ en`. In the worst case (`nh` is a power of two, `en` is one ulp below it, and `nl = −½ulp(nh)`), `|nh+nl|` equals `en` exactly. The certificate is still sound only because the true error is ≤ 9·eps²·scale2, against an `en` of 256·eps²·scale2 (28× slack). This is the same reasoning as the already-audited #194 `_cross_nonzero_stage_bc` (`dec_b`, L710), so I raise no defect. I list it so that nobody tightens `err_n` toward the true error later without also changing the test to `> en` on `|nh|−|nl|`. |

`scripts/check_wp_gate.py --wp S2-5` fails only on the missing `outputs/agent_mailbox/to_claude/S2-5_DONE.md`. The Lead
waived that file (dual-runtime `record_evidence.py`, `HANDOFF_CHECKPOINT.md` and `.bundle` are recorded post-merge),
so it is not counted as a finding.

---

## 2. Checklist results

### 2.1 Exact SHA and file hygiene: PASS
- `git rev-parse HEAD` = `ce440294…`; parent = `24e12949`, a clean single commit on `main`.
- `git diff --stat 24e12949..HEAD` touches exactly 2 files: `ivn/mesh_selfint.py` (+232/−64) and the NEW `tests/test_s2_5_mesh_selfint_near_coplanar_dd.py` (+942).
- There are 0 hunks in `_cross_dd` (L630), `_cross_nonzero_stage_bc` (L697) or `_orient3d_stage_b` (L740). The diff starts at L1434. There are 0 changes to `tests/contracts/*` and `ivn/frames.py`.
- `ast.parse(..., feature_version=(3, 9))` passes on both files. Both files contain `from __future__ import annotations`.
- 0 bare `except:` and 0 `except …: pass` in either file.

### 2.2 Opus Step-2 overrides
- **R1 (finfo.max parity): PASS.** `ok_ulp = isfinite(ulp_u) & (ulp_u > 0)` (L1517) keeps `spacing(finfo.max) = inf` rows out of both `act_eq` and `sub`, so they reach the unchanged `_exact_tip_near_plane(..., float(ulp))` and raise `OverflowError` as before. `test_04` asserts `pytest.raises(OverflowError)` on both paths, and my probe P6 reproduced it. The `2**1023` case (finite spacing) is checked for bit parity. The semantics are not silently changed.
- **R2 (errstate): PASS.** The helper's whole body after the `m == 0` early return runs inside `np.errstate(over, invalid, under="ignore")` (L1510). The caller's block (L1600) now also includes `under`. `test_05` calls the helper directly with no caller errstate and with non-finite tri/tip/ulp under `warnings→error`. My probe P7 used `1e308` coordinates whose DD normal overflows and a `+inf` tip, again with no caller errstate. I saw 0 warnings, and both arrays came back `False`.
- **R3 (outer chunking): PASS.** The `for start in range(0, m, _NEAR_COPLANAR_CHUNK)` loop is outermost (L1601). `match`, `shared_a/b`, `scale` and `idx` are computed per chunk. `tri`, `e1/e2/n`, `n_unc`, `ulp_all`, `keep` and the cache `nh_c…ready_c = None` (L1629) are rebuilt per `(chunk, side)`. The cache is allocated lazily, only on the first non-empty `unc` (`if ready_c is None`), with length `len(tri) ≤ chunk`. `near[start + idx] = True` runs per chunk (L1714). `test_06` asserts 0 `_cross_dd`/Stage-B/`Fraction` calls when Stage A resolves everything.
- **R4 (explicit `n_cert_nz` guard): PASS.** `clear_acc_b[sub] = fin_b & n_cert_nz[sub] & (ad_hi <= lim_lo_dd)` (L1572). `act_eq` also ANDs `n_cert_nz` (L1523). `test_05` checks that `n_cert_nz=False` gives no accept, for both a coplanar tip and an `eq_tip`.

### 2.3 Interval bounds (re-derived independently; u = 2⁻⁵³, eps64 = 2u)
The code matches the spec and the Step-2 review constant for constant:

| Quantity | Code | Check |
|---|---|---|
| `rad_det` | `(1+2eps)(al+err_det)` | (1+4u)/(1+u)² > 1, so it is ≥ `al+err_det`. ✔ |
| `ad_hi` | `(1+2eps)(ah+rad_det)` | ≥ ah+al+err ≥ \|det*\|. ✔ |
| `ad_lo` | `where(ah>rad, (1−eps)(ah−rad), 0)` | Normal case: (1+u)²(1−2u) < 1. Subnormal difference: exact, and rounding is monotone. ✔ |
| `_l1_3`, `H_f`, `L_f` | `((\|x\|+\|y\|)+\|z\|)`, `(l1(n)+l1(c2))+l1(c3)` | Addition depth 4 over 9 non-negative terms. ✔ |
| `E_f` | `3((en+ec2)+ec3)` | 3 roundings; equals the sum of 9 componentwise errors. ✔ |
| `rad_S`, `S_hi` | `(1+4eps)(L_f+E_f)`, `(1+4eps)(H_f+rad_S)` | 1+8u ≥ (1+u)⁶. ✔ |
| `H_lo` | `(1−3eps)H_f` | (1−6u)(1+u)⁵ < 1, so it is ≤ H*. A subnormal H_f is exact. ✔ |
| `S_lo` | `where(H_lo>rad_S, (1−eps)(H_lo−rad_S), 0)` | Same argument as `ad_lo`. ✔ |
| `sens_hi` | `(1+2eps)(S_hi·ulp)+tiny64` | Normal case: (1+4u)/(1+u)² ≥ 1. Underflow: error ≤ 2⁻¹⁰⁷⁵ ≪ tiny64. Overflow gives inf, so `fin_b` = False. ✔ |
| `sens_lo` | `max(0,(1−eps)(S_lo·ulp)−tiny64)` | If the product is subnormal, the result is 0. Otherwise rounding is monotone and stays ≤. ✔ |
| `lim_*` | `4.0 × sens_*` | Exact scaling by a power of two (see F1 for the `-O` caveat). ✔ |
| `fin_b` | `ok_dd & isfinite(ad_hi) & isfinite(lim_hi_dd)` | `ok_dd` = `gate_n & gate_c2 & gate_c3 &` finite `det_h`/`det_l`/`err_det` `& err_det>0`. When the `_orient3d_stage_b` gate fails, it gives `det_h=0, err=inf`, so the row is excluded. ✔ |
| `_SHARED_COPLANAR_ULPS` | `4.0` (unchanged) | ✔ |

- **Operand identities.** `_cross_dd(a,b,c)` = e1×e2 = n*. `_cross_dd(a,c,d)` = e2×rel = c2*. `_cross_dd(a,d,b)` = rel×e1 = c3*. `_orient3d_stage_b(a,b,c,d)` = n*·rel. These match `_exact_tip_near_plane` (L1457-1463), and only absolute values are used.
- **Reject:** `ad_lo > lim_hi_dd` ⇒ \|det*\| > 4·sens*, so the exact result is False. **Accept:** n* ≠ 0 and `ad_hi ≤ lim_lo_dd` ⇒ \|det*\| ≤ 4·sens*, so the exact result is True. **eq_tip:** rel ∈ {0, e1, e2}, so det* = 0 ≤ 4·sens* for any sens* ≥ 0, and the exact result is True whenever n* ≠ 0.
- **Normal cache.** `nz = ~n_unc | (gn & |nh|∞ > en)`. The Stage-A `~n_unc` certificate is sound: on an exact zero normal, n_l1 ≤ ~12·eps·e1m·e2m < 3·n_bnd. Rows that are Stage-C certified zero set `keep[need[zero]] = False` and `clear_rej_b = True`. This is identical to the exact routine's `not any(n)` → False. Rows left undecided (`nz=zero=False`) fall back to `Fraction`.

### 2.4 Runtime verification (`.venv` Python, `PYTHONPATH=$PWD:$PWD/slicer/ImplantVN`, UTF-8 env, `IMPLANTVN_DEMO_BUNDLE_DIR` set)
| Run | Result |
|---|---|
| `pytest -o addopts="" -q tests/test_s2_5_mesh_selfint_near_coplanar_dd.py -k "not test_07"` | **7 passed** (8.51 s) |
| `pytest -o addopts="" -q tests/test_v2_194*.py tests/test_wave19*.py tests/test_wave20_geom*.py` | **238 passed** (34.58 s) |
| `pytest -o addopts="" -q -s … -k test_07` (real_lower + real_upper, `.venv`, `vtk=False` → the VTK guide-build sub-steps were skipped) | **1 passed** (141.70 s) |

Measured `REAL_CASES:` lines (auditor run, `.venv` NumPy, no VTK):
```
REAL_CASES: real_lower closed_ios vtk=False ios_si=10.31s close=19.25s close_sb=1545872 close_ex=0 cap_si=5.27s cap_sb=1668999 cap_ex=0 cap_hits=0 cap_cops=391 slice_sb=42062 slice_delta=0
REAL_CASES: real_upper closed_ios vtk=False ios_si=6.99s close=4.12s close_sb=103941 close_ex=0 cap_si=2.14s cap_sb=402532 cap_ex=0 cap_hits=0 cap_cops=310 slice_sb=5322 slice_delta=0
```
On real_lower, `close_research_scan` (the ios_close flat cap) sends **1,545,872** tips through Stage B with **0** `Fraction` fallbacks, in 19.25 s. This independently confirms the "1.53M → 0 fallbacks" claim on the closed-IOS path. The raw-IOS and 120-face cap-slice parity against the Stage-B-disabled exact path shows a delta of 0 on both jaws.
| `python scripts/check_wp_gate.py --wp S2-5` | FAIL only on the missing `S2-5_DONE.md` (waived by Lead) |

### 2.5 Independent adversarial probe (my own oracle, `warnings.simplefilter("error")` globally, `python -I`, scratch file outside the repo)
I wrote an independent per-row exact-`Fraction` reference that loops `_exact_tip_near_plane` over the tips, with no Stage A. I compared `_near_coplanar_shared` against it:

| Probe | Rows | Mismatch | Fraction fallbacks |
|---|---|---|---|
| P1 boundary: SE(3)-rotated, tips at {0,1,2,4,8,12,16,20,30,50,100,1e3,1e6}·ulp off-plane, scales 1/100/1000/1e5, shared 2 & 0 | 12,000 | **0** | 0 |
| P2 duplicate-coordinate distinct-ID tips (`eq_tip`, shared 0) | 2,000 | **0** | 0 |
| P2b `t2 ≡ t1` coordinates with distinct IDs (all 6 tips `eq_tip`, expect all True) | 2,000 | **0** (2000/2000 True) | 0 |
| P3 exact collinear (integer, a+k·d) + near-collinear (1e-9) | 2,000 | **0** | 0 |
| P4 extreme scales 2⁻¹⁰⁶⁰ (subnormal), 8·5e-324, 1e-310, 1e-160, 2⁻³⁹⁹, 2³⁹⁹, 2⁶⁰⁰, 1e300 (coplanar tips) | 4,800 | **0** | all (out of DD gate, so routed to `Fraction` as required) |
| P5 NaN/±Inf mix | 300 | **0** (all False) | 0 |
| P6 `finfo.max` | 1 | `OverflowError` raised, matching the exact path | — |
| P7 direct helper: DD-overflow normal (1e308) and `inf` tip, no caller errstate | 2 | both rej/acc False, 0 warnings | — |
| P8 chunk sizes 1 / 7 / 256 / 65,536 against the exact oracle | 3,000 | **0**, bit-identical | 0 |

Total: about 26k rows, 0 mismatches, 0 RuntimeWarnings. Out-of-gate scales (≤ 2⁻³⁹⁹, ≥ 2³⁹⁹) correctly route to `Fraction`, as spec §0 requires.

---

## 3. Pass/fail reasoning
- There are no P0/P1 findings. Soundness is proved one constant at a time (§2.3) and confirmed empirically (§2.4–2.5) against two independent exact oracles: the author's and mine. The 4 P3 items are about hardening and evidence only.
- The scope is file-disjoint, and the #194 primitives are untouched.
- R1–R4 are all present in code and tested.
- **Verification level:** synthetic plus `.venv` NumPy runs, on macOS. This is **not** a `PythonSlicer`/VTK run, **not** Windows, and **not** clinical acceptance. The real_lower 0.23 mm `build_dt` speedup must be recorded by the Lead post-merge (F3).
