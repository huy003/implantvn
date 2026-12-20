# AUDIT S3-GEOM-2 — Fine 0.23 mm STL wall check (independent Step 5, Opus 5.5 High)

- Audited: `cb0399d6` vs base `61816d59` (worktree `AUDIT-S3-GEOM-2`), 20/12/2026.
- Label: RESEARCH ONLY / ESTIMATED. No workstation or clinical acceptance.

## VERDICT: PASS (P0 = 0 · P1 = 0 · P2 = 2 · P3 = 4)

No adversarial thin feature got through the full gate. Of 81 analytic meshes, 0 slipped past it: every genuinely thin feature still fails, both in its own region and globally. The W-1 change is strictly stricter than base. The new rim retry relaxes the check only within a bounded band of about 0.5R next to a certified inscribed ball (P2-1, documented below).

## 1. Scope and hygiene — OK
- `git diff 61816d59..HEAD --name-only` shows only `ivn/guide_body.py` and `tests/test_s3_geom_2_fine_stl_wall_check.py`. There are 0 changes under `tests/contracts/`, `slicer/` or `scripts/`.
- Python 3.9 AST (`feature_version=(3, 9)`) parses both files.
- `check_windows_readiness.py --strict`: 373 files, 0 findings. `check_portability.py`: 0 violations. `check_wp_gate.py --wp S3-GEOM-2`: OK.

## 2. Line-by-line analysis of `min_wall_thickness`
- **`combine` (W-1 retries).** For origins with a firm (opposing-sheet) retry, the value becomes the **minimum** firm retry. Before, it was the maximum over all retries, so the new value is always ≤ the old one. It can never pass a case the base rejected. Measured: thin cases gained 18–843 newly failing points each, for example 370–843 on the 2.0–2.55 mm annuli.
- **`rim_retry`** runs only when `0 < fail_below_mm <= cap_mm` and only on non-firm origins still below the limit. A point is accepted only if all three hold:
  - the inward test (`d·n ≤ -0.1` against every incident face, with both faces checked for edge samples) passes;
  - the cast ray's first face is an exit face with chord ≥ 2R, or a firm hit (and a firm hit below the limit still fails);
  - unsigned distances to **all** triangles show full and half balls of radius ≥ R at 1.5R and ≥ R/2 at 0.75R.

  Because 1.5R < 2R ≤ t, both centres lie on a verified interior segment, so both balls are truly inside the solid, cavities included. Accepted value: `min(r, diameter) ≥ limit`. `n_invalid` drops only when such a valid inward first-exit ray exists, the same rule as the pre-existing retries (W-3/W-4).
- Direction search is capped at 48 faces / 32 directions. The cap can only deny a rescue, never grant one.

## 3. Adversarial probes (independent NumPy meshes, MT 0.23 mm, tilted pose, T = 3, LIMIT = 2.601168)
Each feature's region minimum was compared against the same mesh under base.

| Family (cases) | New: region min / gate | Note |
|---|---|---|
| Box fin w 0.4–2.4 × h 0.35–3.0 on a ≥ 5 mm block (24) | 0.12–2.35, all FAIL | root/tip rescues ≤ 13 pts/case; fin sides firm |
| Ridge apex 60/74/84° (3) | 0.33 / 0.45 / 1.24, FAIL | 90/100°: 3.0 in-ridge (convex edge of thick body) |
| Short knife wedges 40/60°, h 0.5/1.0 (4) | 0.018–0.082, FAIL | |
| Tapered lip 2.0→0.3/1.2/2.0, flat 2.4 (4) | 0.11–0.24, FAIL | |
| Ramp/opposing shelf 1.5/2.0/2.4 mm by a thick wall (3) | 1.4955 / 1.9954 / 2.3956, FAIL | firm nearest sheet wins |
| Sphere/box cavity, ceiling 0.5/1.0/1.5/2.2 (8) | ≈ ceiling (0.49–2.20), FAIL | |
| Needle d 0.6–2.4 (4) | 0.09–1.63, FAIL | |
| Bar bridge a 1.2/2.0/2.4 × L 0.8/2.0 (6) | 0.17–2.29, FAIL | |
| Pinhole webs 0.6/1.5/2.2 (3) | 0.59 / 1.47 / 2.17, FAIL | |
| Annulus wall 2.0/2.4/2.55 (3) | 1.99 / 2.39 / 2.54, FAIL | 2.8/3.0: PASS (base falsely failed on rims) |
| Rounded-box controls (2) | 3.0 / 2.885, PASS | |
| Open mesh, 40-face hole (1) | PASS in new **and base** | P3-1 |
| Frustum knobs / trapezoid ridges (12) | see P2-2 | |

**Native vs pure Python** (`IVN_DISABLE_NATIVE_BVH=1 IVN_USE_NATIVE_CPP=0`), 69 cases: max |Δ| = 2.2e-14, 0 per-point pass/fail flips.

## Findings
- **P2-1 (new, documented relaxation, not a hole).** `rim_retry` accepts a surface point whose limit-diameter ball is up to 0.5R ≈ 0.65 mm away, and whose half ball is up to 0.25R away. The pair band `|n_j·n_k| ≤ 0.28` covers 74–106°, not only "near-90°" rims as the docstring says.
  - Reproduction: 74° ridge, apex z = 2.5, on a 5 mm block (`(z-2.5)·sin37° + |x|·cos37° ≤ 0`, |y| ≤ 2.5), MT 0.23, rotation xyz (17, 29, 11)°. 57 apex points rescued (base 1.08 → new 2.61, e.g. p ≈ (0.18, -0.82, 2.26)). Analytic: the smallest R = 1.3 ball tangent to both flanks has a gap of 0.63 mm, so strict Hildebrand LT(δ = 0.25) < LIMIT there.
  - The gate still FAILS on the flanks (region min 0.45). Likewise fin root/tip points (≤ 13 per case) and pinhole-web rim points (≤ 93) are rescued while the gate still fails.
  - Advice: state the 0.5R/0.25R certificate and the 74–106° band in the docstring. Add a regression test that a 74–84° ridge on a thick block still fails as a whole. Not blocking.
- **P2-2 (pre-existing, not a regression).** Stubby tapered protrusions with flank taper > 16° pass in **both base and new** at t = 3.0 (frustum knob 2.6→1.3 mm, h 0.5–1.0; 2.0→0.8, h 0.6; 3.0→1.2, h 0.9). The ray metric sends vertex rays into the block, so no thin reading appears. This needs its own WP (e.g. medial/ball-based local thickness); it is outside S3-GEOM-2.
- **P3-1 (pre-existing).** `min_wall_thickness` does not detect an open mesh: a 40-face hole passes in base and new. The pipeline guards this with a closed-manifold, signed volume > 0, single-component check (`guide_body.py:2304`) before the wall gate, and `guide_hug` also checks closed and outward. `guide_window.py:1008` relies on its upstream mesh.
- **P3-2 (perf).** The per-origin Python loop in `rim_retry` makes failing thin synthetic cases 2–4× slower; they still run under a second. An inverted 95k-vertex mesh took > 16 min in base and new alike, due to the pre-existing per-point `bound()`. The pipeline rejects inverted meshes before this point.
- **P3-3 (docs).** The docstring says "mép gần vuông" ("near-square edge"), but the accepted band is 74–106°. See P2-1.
- **P3-4 (env naming, pre-existing).** `IVN_USE_NATIVE_CPP=0` does **not** disable the native BVH in `guide_body`; only `IVN_DISABLE_NATIVE_BVH=1` does. My parity runs set both. Re-check any earlier "pure Python" claims made with only `IVN_USE_NATIVE_CPP=0`.

## 4. Runtime verification
- `.venv` 3.14.6 with native BVH (`IVN_BVH_LIB`), `-o addopts=""`, no xdist: `test_s3_geom_2_fine_stl_wall_check.py` + `test_guide_body*.py` + `test_guide_pipeline*.py` + `test_guide_window*.py` → **131 passed, 2 skipped** (297 s).
- `.venv`, native disabled: the new test file → **15 passed** (82.9 s).
- Rosetta PythonSlicer 3.9.10 (x86_64, `PY_CACHED`, `PYTHONUTF8=1`, universal `libivn_bvh`): the new test file → **15 passed** (6.6 s).
- Real cases, PythonSlicer default backend, 0.23 mm, `prepare_only=False`, pinned span, `run_guide_from_pose` with the panel's arguments:
  - `real_upper` 14/7: **BLOCKED_FAIL_CLOSED**, wall 2.5115 < 3.0 − 0.3988. This matches the developer and is honestly blocked.
  - `real_upper` 16/8.5: **BLOCKED** before SDF (degenerate input face). Matches the developer.
  - `real_lower` 16/8.5: the pipeline **exported** in both new and base. The gate passed, and the pipeline's own checks (closed manifold, 1 component, signed volume > 0, float32 round-trip) passed before export. My independent STL readback (genus, self-intersections, wall recheck) and the .venv MT runs were **killed by the session timeout and not completed**. So under the PythonSlicer default backend, the "unlock" of lower 16/8.5 is not attributable to this WP. The developer's MT-path unlock claim was **not independently reproduced**.

## Verification tier
Synthetic analytic + adversarial (81 meshes, native/Python parity) + pytest .venv + PythonSlicer 3.9.10 test file + real-case PythonSlicer gate outcomes: upper ×2 blocked; lower exported, readback incomplete. Not run on Windows. No clinical acceptance.
