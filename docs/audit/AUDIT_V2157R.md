VERDICT: PASS
Audited Commit SHA: 8cabad91
Main Base SHA: 758c18e2
Finding Counts: P0: 0 | P1: 0 | P2: 0 | P3: 2

# AUDIT-V2157R — Independent Opposite-Model Technical Re-Verification (`V2-157` R2)

- **Branch / Worktree:** `team/AUDIT-V2157` (`/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157`)
- **Prior Audited Commit (`AUDIT_V2157.md`):** `b8c31ada` (`FAIL` — `P0: 0 | P1: 3 | P2: 5 | P3: 2`)
- **R2 Fix Commit (`HEAD`):** `8cabad9139f275bf92c1609dad23b301868dd19e` (`8cabad91`)
- **Current `main` Base:** `758c18e2dcbf4ff663289e826c14521bb1cf2775` (`758c18e2`)
- **Blocking Gate:** **PASS** (`P0 == 0` and `P1 == 0`; all `3 P1 + 5 P2 + 2 P3` findings from `AUDIT_V2157.md` are cleanly closed without weakening clinical thresholds, introducing `SE(3)` pose drift, mutating `ReviewGraph`, leaking synthetic/PHI/F06 identifiers, or touching `tests/contracts/`).
- **Verification Tier Disclaimer:** Verified on deterministic analytic phantoms and local `real_lower` / `real_upper` BlueSky demo bundles in both `.venv` Python `3.14.6` and headless 3D Slicer `PythonSlicer` `3.9.10`. **NOT clinically validated and NOT clinical-ready** (Windows clinic workstation execution and specialist clinical validation have not been performed).

---

## 1. Git Lineage, Scope & Contract Isolation

- `git rev-parse HEAD` -> `8cabad9139f275bf92c1609dad23b301868dd19e` (`8cabad91`)
- `git rev-parse main` -> `758c18e2dcbf4ff663289e826c14521bb1cf2775` (`758c18e2`)
- `git diff --stat main...HEAD -- tests/contracts/` -> **empty** (`0` contract files touched)
- `git merge-tree --write-tree main HEAD` -> **`347a7db9533cb1ee869bb012796acbde4b5bfdb7`** (exit `0`, conflict-free merge against current `main`)
- `git diff --stat 2311312f..8cabad91` (R2 fix commit): strictly confined to the 4 `V2-157` files (`ivn/cpr_distortion_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py`, `tests/test_v2_157_cpr_curvature_and_obliquity_distortion_qc.py`, `outputs/agent_mailbox/to_claude/V2-157_DONE.md`; `1389` insertions, `163` deletions; `0` edits to `docs/audit/AUDIT_V2157.md` or `tests/contracts/`).

---

## 2. Closure Verification of All Prior `AUDIT_V2157.md` Findings (`10 / 10` Closed)

| Prior ID | Prior Finding Summary | R2 Resolution & Independent Verification Evidence (`.venv 3.14.6` & `PythonSlicer 3.9.10`) | Status |
|---|---|---|---|
| **`P1-1`** | Acute hairpin (`90° < kink < 180°`) Menger circumradius diverged to `1.76×10⁶ mm`, suppressing `CAUSTIC_SLICE_FOLDOVER_RISK`, plus `90°` vertex bisector flip | `ivn/cpr_distortion_qc.py:813-833, 915-933` & `cpr_distortion_step.py:708-728, 797-810`: For `dot_uv <= 0.0`, caps radius at inscribed tangent-fillet $R_{\text{fillet}} = \frac{L_{\min}\sin\alpha}{2(1-\cos\alpha)} = \frac{L_{\min}}{2\tan(\alpha/2)} \to 0^+$ as $\alpha \to 180^\circ$, with $C^1$-continuous Hermite cubic blend across `dot_uv in [0.0, 0.1]` (`84.26°..90.0°`, mathematically guaranteed $R_{\text{fillet}} < R_{\text{Menger}}$ so thresholds are never weakened) and separate leg tangents when `dot_tie <= 1e-6`. Exact repro: `beta=1.41e-6 -> R_min=0.0 mm (FAIL: ARCH_CURVE_SELF_INTERSECTS, CAUSTIC_SLICE_FOLDOVER_RISK)`; `beta=1.42e-6 -> R_min=7.1e-6 mm (FAIL: CAUSTIC_SLICE_FOLDOVER_RISK)`; `beta=1e-2 -> R_min=0.050000417 mm (FAIL)`; `beta=0.5 -> R_min=2.553419212 mm (FAIL)`; equal-leg `L=30 mm, 179.9999° -> R_min < 1e-3 mm (FAIL)`. Strictly decreasing across 200-step `60°..179.999°` sweeps; $C^1$ second-difference `< 1e-11` across `84.26°` & `90.0°`; `179.9°` parallel ridge obliquity `0.1°` (no `89.95°` flip); `32×` `SE(3) 1000 mm` max drift `1.56e-13` (`3.14.6`) / `1.53e-13` (`3.9.10`). | **CLOSED** |
| **`P1-2`** | Non-local CPR slab fold-over blind spot (`OMEGA` `4 mm` limb gap & `355°` near-closing loop silently `PASS`ed) | `ivn/cpr_distortion_qc.py:437-547` & `cpr_distortion_step.py:360-469`: Added `O(2)`/`SE(3)`-invariant `_nonlocal_slab_foldover` detecting segment/sub-segment distance `<= 2*half_w + _btol(2*half_w)` for arc-length separation `>= pi*half_w`. Exact `OMEGA` (`4 mm` gap, `half_w=10 mm`), staggered-vertex `OMEGA`, and `355°` loop (`R=20, half_w=10`) all return `status="FAIL", failure_reasons=("CAUSTIC_SLICE_FOLDOVER_RISK",)` across `32/32` `SE(3) 1000 mm` poses. Analytic tangent-bulb `OMEGA` boundary probe: `19.98 mm` limb gap -> `FAIL`, `20.02 mm` limb gap -> `PASS`; tight passing semicircle `R=12.5/half_w=10` (`ratio=1.25`) and `240°` horseshoe `R=20/half_w=10` remain `PASS`. | **CLOSED** |
| **`P1-3`** | Monkeypatch bypass via unpinned `math.*`, unpinned wrapper helpers, unpinned `_btol`/`_fmatch`, and unpinned `phi_f06_guard._validate_clean_identifier_impl` | `ivn/cpr_distortion_qc.py:64-83, 1042-1105, 1521-1555` & `cpr_distortion_step.py:58-103, 471-548, 1311-1332`: Both modules bind at import time and verify live identity of `math.{isfinite, hypot, atan2, degrees, cos, pi}` (using `float("inf")` instead of `math.inf`), `fractions.Fraction`, `unicodedata.normalize`, `json.dumps`, `phi_f06_guard.{validate_clean_identifier, _validate_clean_identifier_impl, _fold_diacritics_ascii, _has_forbidden_unicode, _has_non_latin_script_letter, _has_phone_match, validate_clean_nested_payload, validate_strict_dataclass_dict, validate_closed_failure_reasons, DICOM_GEOMETRY_ALLOWLIST_KEYS}`, `ivn.review.{ReviewGraph, Artifact, ALLOWED}` (including in-place `ALLOWED` key-set equality), all 5 dataclass classes/`__post_init__`/`validate`, `_btol`, `_fmatch`, and all 22 own functions of `cpr_distortion_step`. All `50` independent monkeypatch vectors failed closed with zero PHI/F06 echo on both runtimes; `math.inf = -1.0` did not affect execution. | **CLOSED** |
| **`P2-1`** | Engine-vs-wrapper `DICOM_GEOMETRY_ALLOWLIST_KEYS` inconsistency (`"image_position_patient_mm"`, `"image_orientation_patient"`) | `ivn/cpr_distortion_qc.py:166-167` & `cpr_distortion_step.py:166-167`: Both `_guard_id` functions reject `_ORIG_DICOM_GEOMETRY_ALLOWLIST` with zero-echo `PHI_MARKER_DETECTED`. Verified identical rejection across `curve_id`, `site_id`, `case_id`, `case_tag`, and `ReviewGraph` artifact IDs. | **CLOSED** |
| **`P2-2`** | `validate_clean_nested_payload(max_nodes=10_000)` rejected valid batches within `64 × 512` limits | `cpr_distortion_step.py:1291`: Scaled `max_payload_nodes = max(10_000, 256 + len(verified_curves) * 96 + total_sites * 12)`. Independently verified `3 × 512`, `64 × 20`, and full declared ceiling **`64 × 512` (`32,768` sites)** all `PASS` cleanly on both runtimes, while `65` curves still fails closed (`INVALID_BATCH_SIZE`). | **CLOSED** |
| **`P2-3`** | `_segments_intersect_2d` catastrophic cancellation false negatives at high aspect ratios | `ivn/cpr_distortion_qc.py:314-354, 381-403` & `cpr_distortion_step.py:243-283, 308-329`: Exact `fractions.Fraction` orientation predicate fallback when `max_len > 1e3 * min_len` or `abs(denom_unit) <= 1e-6`. Verified exact `AUDIT_V2157` repros + **`0 / 2,000` false negatives** across arbitrary 2D-rotated multi-scale crossings (`l1, l2 in [1e-9, 1e3] mm`, relative angles `[1e-12, 1] rad`, translations `[-500, 500] mm`) on both runtimes. | **CLOSED** |
| **`P2-4`** | `slice_thickness_mm` role undocumented in output contract | `ivn/cpr_distortion_qc.py:13-15, 581-582, 1385-1386` & `cpr_distortion_step.py:13-15, 1167`: Validated strictly positive finite float and emitted explicitly with `"slice_thickness_role": "informational_metadata"` (no hardcoded clinical threshold). | **CLOSED** |
| **`P2-5`** | `SE(3) 1000 mm` symmetric segment tie flip & short-segment (`0.1`/`0.01 mm`) collinear radius drift | `ivn/cpr_distortion_qc.py:806-809, 949` & `cpr_distortion_step.py:701-704, 828`: Added `_THETA_TIE_EPS = 1e-12` canonical lowest-index tie-breaker (`closest_segment_index == 7` on `32/32` `SE(3) 1000 mm` poses) and scale-aware `collinear_eps = min(1e-6, max(1e-12, 1e-11 / max(1e-6, min_leg)))` (`min_radius_of_curvature_mm is None` on `32/32` `SE(3) 1000 mm` poses at both `0.1 mm` and `0.01 mm`). | **CLOSED** |
| **`P3-1`** *(R1)* | `~1e307` centroid sum overflow & `half_slab_width_mm = 1e-320` unchecked ratio overflow | `ivn/cpr_distortion_qc.py:746-750, 853-855` & `cpr_distortion_step.py:644-648, 746-748`: Pre-scaled `sum(v[k] * inv_n for v in rel0)` (`30` points at `1e307` -> `PASS` with `0.0` out-of-plane deviation) and explicit finite ratio check (`1e-320` fails closed with `CprDistortionQCError`). | **CLOSED** |
| **`P3-2`** *(R1)* | `_inspect_review_graph_readonly` accepted bogus `Artifact.state` & standalone `CprSliceSiteResult` allowed `corr > meas` | `cpr_distortion_step.py:603-604` & `ivn/cpr_distortion_qc.py:723-724`: Rejects `raw_art["state"] not in _ORIG_REVIEW_ALLOWED_STATES` with zero echo (`"FAKE_STATE"` not in message) and enforces `0.0 <= corr <= meas` in `CprSliceSiteResult.__post_init__`. | **CLOSED** |

---

## 3. Dual-Runtime Independent Probes & Local Real Demo Bundles (`real_lower`, `real_upper`)

Executed an independent verification probe importing `ivn` and `ImplantVNLib` strictly from `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157` (`IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`) on **both** required runtimes:

1. **`.venv/bin/python` (`3.14.6`):** `AUDIT_V2157R_PROBE_PASS` (exit `0`)
2. **Headless `PythonSlicer` (`3.9.10`, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`):** `AUDIT_V2157R_PROBE_PASS` (exit `0`)

Key dual-runtime invariants & `real_lower` / `real_upper` clinical demo bundle results (identical to 6+ decimal places across Python `3.14.6` and `PythonSlicer 3.9.10`):

- **`real_lower` (`CBCT_LPS` volume `(450, 550, 550)`, `2` IOS/anatomy meshes):**
  - Smooth real-anchored arch: `status="PASS"`, `R_min = 19.105245 mm`, `caustic_safety_ratio = 1.910524`, `total_arch_length_mm = 59.924526 mm`.
  - Real-anchored wide-slab + `30°` oblique cut: `status="FAIL"`, `failure_reasons = ("CAUSTIC_SLICE_FOLDOVER_RISK", "SLICE_OBLIQUITY_EXCEEDED", "RIDGE_WIDTH_EXAGGERATION_EXCEEDED")`.
  - Real-anchored `170°` acute hairpin (`P1-1`) & `4 mm`-gap `OMEGA` (`P1-2`): both `status="FAIL"` with `"CAUSTIC_SLICE_FOLDOVER_RISK"`.
  - `16×` `SE(3) 1000 mm` rigid transforms (`ivn.frames.assert_rigid` verified): `0` status/reason flips; max metric drift `4.12e-12` (`3.14.6`) / `4.11e-12` (`3.9.10`).
  - `ReviewGraph` read-only check on 4-curve batch: `review_graph_attached=True`, `review_graph_mutated=False`, deep-copied `rg.a` & `rg.log` bit-for-bit unchanged, `0` artifacts in `"approved"`, `evidence_tier="ESTIMATED"`, `review_mode="draft_ai"`, `requires_doctor_confirmation=True`, `phi_free=True`, `allow_nan=False` JSON clean.
- **`real_upper` (`CBCT_LPS` volume `(262, 394, 394)`, `2` IOS/anatomy meshes):**
  - Smooth real-anchored arch: `status="PASS"`, `R_min = 23.585032 mm`, `caustic_safety_ratio = 2.358503`, `total_arch_length_mm = 73.975596 mm`.
  - Real-anchored wide-slab + `30°` oblique cut, `170°` acute hairpin (`P1-1`), and `4 mm`-gap `OMEGA` (`P1-2`): all `status="FAIL"` with exact expected closed failure codes.
  - `16×` `SE(3) 1000 mm` rigid transforms (`ivn.frames.assert_rigid` verified): `0` status/reason flips; max metric drift `4.23e-12` (`3.14.6`) / `4.18e-12` (`3.9.10`).
  - `ReviewGraph` read-only check: `0` mutations, `0` `"approved"` states, `allow_nan=False` JSON clean.
- **Engine-vs-Wrapper Random Parity:** `50 / 50` randomized 3D wavy/multi-site curves matched identically between `evaluate_cpr_distortion_qc` and `cpr_distortion_diagnostics`.

---

## 4. Sequential Pytest & Repository Static Gates

- **Single-thread pytest (with real demo bundles active, `0` skipped):**
  - `PYTHONDONTWRITEBYTECODE=1 IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles PYTHONPATH="$PWD:$PWD/slicer/ImplantVN" .venv/bin/python -m pytest -q -n 0 --tb=short -rs -p no:cacheprovider tests/test_v2_157_cpr_curvature_and_obliquity_distortion_qc.py` -> **`22 passed in 13.83s`**
- **Portability Gate:** `.venv/bin/python scripts/check_portability.py ivn slicer scripts` -> **`OK: 0 portability violations found.`**
- **Windows Readiness Gate:** `.venv/bin/python scripts/check_windows_readiness.py ivn slicer scripts` -> **`Windows readiness: 276 files, 0 findings (advisory)`**
- **WP Anti-Shortcut & Anti-Overfit Gate:** `.venv/bin/python scripts/check_wp_gate.py --wp V2-157 --base main` -> **`OK: WP V2-157 passed anti-shortcut & anti-overfit gate.`**
- **Git Whitespace / Conflict Marker Check:** `git diff --check main...HEAD` -> **clean (`0` output, exit `0`)**
- **Python 3.9 AST & Hygiene Gates:** `ast.parse(..., feature_version=(3, 9))` -> **`AST_39_OK 3`** across all 3 `V2-157` Python files; **`0`** `re` imports in production modules; **`0`** legacy ortho branding tokens across all 4 `V2-157` files.

---

## 5. Non-Blocking Advisory Observations (`P3: 2`)

### `P3-1` — Secondary `CAUSTIC_SLICE_FOLDOVER_RISK` Omitted on Self-Crossing Curves Entering Partial Arc-Separation Polygon (`Case B`)
- **Files:** `ivn/cpr_distortion_qc.py:509-546`, `slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:431-468`
- **Details:** When $s_j - s_{i+1} < \pi \cdot \text{half\_w} \le s_{j+1} - s_i$ (`Case B`), `_nonlocal_slab_foldover` minimizes segment-to-segment distance over the 5 boundary edges $\partial\Omega$ of $\Omega = \{(u, v) \in [0, 1]^2 : v L_j - u L_i \ge \text{req\_d}\}$ without checking interior 2D crossing (unlike `Case A` at line 497). By strict convexity of $\|Q(v) - P(u)\|^2$, an interior minimum in $\text{int}(\Omega)$ exists **if and only if** segments $i$ and $j$ ($j \ge i + 2$) literally cross in 2D (`distance == 0`), which **always** triggers `curve_self_intersects=True` and fails closed (`status="FAIL"`, `failure_reasons=("ARCH_CURVE_SELF_INTERSECTS",)`). Zero false `PASS` is possible (e.g., 4-segment loop $L=(200, 15, 15, 200)\text{ mm}$ with $65^\circ$ turns and `half_w=10 mm` returns `status="FAIL", SI=True`, omitting only secondary `"CAUSTIC_SLICE_FOLDOVER_RISK"`).

### `P3-2` — `CprDistortionQC.__post_init__` Calls `self.validate()` Instead of `_ORIG_VALIDATE_QC(self)`
- **File:** `ivn/cpr_distortion_qc.py:1138-1139`
- **Details:** `CprDistortionQC.__post_init__` delegates via dynamic `self.validate()` lookup rather than module-load-pinned `_ORIG_VALIDATE_QC(self)`. Neither `evaluate_cpr_distortion_qc` (which calls `_ORIG_ASSERT_QC_INTEGRITY()` at entry) nor `cpr_distortion_diagnostics` (which checks `_ORIG_QC_VALIDATE` and runs `_ORIG_INDEPENDENT_RECOMPUTE`) can be bypassed, so no forged `PASS` can reach any evaluator or diagnostic payload; calling `_ORIG_VALIDATE_QC(self)` in `__post_init__` is purely defense-in-depth for direct constructor calls.
