VERDICT: FAIL

# Independent Adversarial Audit — `AUDIT-V2141` (`V2-141` @ `b54979e`) · Neon Extra

- **Audited Commit SHA:** `b54979e` (`team/AUDIT-V2141`)
- **Main Base SHA:** `0cb110f`
- **Finding Counts:** `P0: 0 | P1: 3 | P2: 5 | P3: 2`
- **Scope & Read-Only Compliance:** Audited the 4 `V2-141` files (`ivn/mua_drawpath_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/mua_drawpath_step.py`, `tests/test_v2_141_mua_drawpath_and_screw_clearance_qc.py`, `outputs/agent_mailbox/to_claude/V2-141_DONE.md`). Strictly read-only on all code/test/script/mailbox paths; only `docs/audit/AUDIT_V2141.md` created.
- **Verification Level:** Static gates + Python 3.14.6 (NumPy `2.5.1`, pytest `9.2.0`) standalone adversarial probes inside sandbox `cwd`. External `.git` worktree links, `PythonSlicer 3.9.10`, `resource_guard.py`, and `real_lower`/`real_upper` demo bundles are sandbox-blocked and deferred to Lead verification.

## 1. Static Gates & Baseline Verification

| Check | Result | Evidence |
|---|---|---|
| Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) | **PASS** | `AST_39_OK: 3` (`mua_drawpath_qc.py`, `mua_drawpath_step.py`, `test_v2_141_*.py`) |
| `python3 scripts/check_portability.py ivn slicer scripts` | **PASS** | `OK: 0 portability violations found.` |
| `python3 scripts/check_windows_readiness.py ivn slicer scripts` | **PASS** | `Windows readiness: 276 files, 0 findings (advisory)` |
| Canonical `ivn.phi_f06_guard` reuse & zero legacy ortho branding | **PASS** | `0` `import re` / duplicated regexes; `"ortho"` occurs only in `"orthogonal"` comments/docstrings; `0` hardcoded clinical/vendor defaults across `MuaSiteSpec`, `MuaDrawPathThresholds`, and `evaluate_mua_drawpath_qc` |
| `pytest -q tests/test_v2_141*.py` (raw system Python 3.14.6) | **BLOCKED (env)** | Collection fails with `ModuleNotFoundError: No module named 'pydicom'` via `ImplantVNLib/logic/__init__.py:5` -> `layers.py:16` -> `ivn/geom/dicom_io.py:33`. With an in-memory `pydicom` stub excluding `real_lower`/`real_upper`: **`9 passed, 1 deselected in 0.37s`** |
| Passed adversarial probes | **PASS** | Rodrigues rotation vs exact quaternion oracle (`1000` trials, max err `6.114e-16`); `1e200`/`1e308`/`1e-200`/`1e-299` scale-safe normalization & `1e-300`/`1e-320` fail-closed subnormal rejection (`0` NaN/Inf/warning); non-hemisphere rejection (`0/700` false accepts); `102/102` PHI/DICOM/F06/homoglyph/bidi/control rejections (`0` false accepts, `0` echo/`__cause__` leaks) + clean Vietnamese (`"Hàm dưới: răng 46"`, `"huấn_luyện_mô_hình"`); `20/20` exact-boundary stability & `1e-6` violation detection across all 6 failure codes on generic asymmetric arch; forged `PASS`, `EvilFloat`/`EvilInt`/`EvilTuple`/`EvilStr`, class `@property` shadowing, triple-`.validate()` monkeypatch, and `ReviewGraph` `100%` immutability (`allow_nan=False` JSON) |

---

## 2. Blocking Findings (`P1: 3`)

### `[P1-1]` `ivn/mua_drawpath_qc.py:385-445` — `_solve_minimax_spherical_cap` breaks `SE(3) 1000 mm` invariance by up to `1.56e-5 mm` (causing `10/32` exact-boundary `PASS -> FAIL` flips) and loses small-cone accuracy

1. **Suboptimal `tie_eps` candidate averaging (`ivn/mua_drawpath_qc.py:429-441`):**
   - Around a 2-point minimax spherical cap of half-angle $\theta$, moving the candidate center $d$ perpendicular to the great circle increases $\max_i \angle(u_i, d)$ quadratically: $\Delta\theta \approx \tfrac{1}{2}\cot(\theta)\,\delta^2$. Consequently, `tie_eps = max(1e-13, 1e-12 * best_ang)` admits **distinct, non-optimal 3-point circumcenter candidates up to $\delta = \sqrt{2\,\text{tie\_eps}\tan(\theta)} \approx 2.5\times 10^{-7}\text{–}4\times 10^{-6}\text{ rad}$ away** from the mathematically unique open-hemisphere minimizer. Under `SO(3)` rotation, floating-point rounding toggles membership in `ang <= best_ang + tie_eps`, causing discontinuous jumps in `optimal_draw_path_lps` and `platform_plane_step_mm`.
   - **Repro (deterministic, `seed=777`, `32x SE(3) 1000 mm`):** 3 coplanar ($z = 0$) clinical sites at `(-18,-20,0)`, `(18,-20,0)`, `(0,20,0)` (`40 mm` span along Y), `u0 = (sin θ, 0, cos θ)`, `u1 = (-sin θ, 0, cos θ)`, `u2 = (0, sin(-(r - d_crit)), cos(-(r - d_crit)))` where `d_crit = sqrt(2 * max(1e-13, 1e-12 * θ) * tan(θ))` and `r = acos(cos(θ) * cos(d_crit))` (true unique draw path `(0, 0, 1)`, true `platform_plane_step_mm = 0.0 mm`):
     - `θ = 10°`: `ref_step = 4.962e-6 mm` (expected `0.0`), `max_draw_drift = 1.240e-7 rad` (`12,400x` above `1e-11`), `max_step_drift = 4.962e-6 mm` (`496,200x` above `1e-11`).
     - `θ = 15°`: `max_draw_drift = 1.873e-7 rad`, `max_step_drift = 7.491e-6 mm`, **`2/32` exact-boundary `PASS -> FAIL` flips**.
     - `θ = 30°`: `max_draw_drift = 3.888e-7 rad`, `max_step_drift = 1.555e-5 mm`, **`10/32` exact-boundary `PASS -> FAIL` flips**.
     - **6-site amplification (`θ = 30°`, 4 sites near circle boundary):** pulls `optimal_draw_path_lps` by **`7.245e-7 rad`** (`ref_step = 2.898e-5 mm` vs true `0.0 mm`).

2. **3-point circumcenter cancellation on rotated small cones (`ivn/mua_drawpath_qc.py:389-408`):**
   - Computing `e1 = unique[j] - ui`, `e2 = unique[k] - ui`, and `cr = np.cross(e1u, e2u)` loses $\log_{10}(1/r)$ digits along the cone axis whenever the axes are not coordinate-aligned, creating $O(\varepsilon_{\text{mach}}/r)$ angular error (masked in `test_minimax_spherical_cap_3e9_cone` only because the test used an axis-aligned equilateral triangle where `mean_v` coincided with `+Z`).
   - **Repro (`seed=101`, `16x SE(3) 1000 mm`, asymmetric acute triangle `phis = [0°, 100°, 210°]` on `20 mm` circle):**
     - `r = 1e-8 rad`: `SE(3)` draw drift **`1.621e-9 rad`**, `platform_plane_step_mm` drift **`4.616e-8 mm`** (`4,616x` above `1e-11`).
     - `r = 1e-7 rad`: `SE(3)` draw drift **`1.336e-9 rad`**, `platform_plane_step_mm` drift **`3.765e-8 mm`** (`3,765x` above `1e-11`).
     - `r = 1e-5 rad`: `SE(3)` `platform_plane_step_mm` drift **`5.962e-10 mm`** (`60x` above `1e-11`).
     - Random fuzz (`seed=2026`, `2000` trials): up to **`1.559e-9 rad` (`~9–15%`) suboptimality** vs exact circumcenter on small cones (`1e-10..1e-5 rad`).

- **Fix:** For small triangles (`max_edge < 1e-2`), project `(ui, uj, uk)` onto the tangent plane at their unit mean `m`, solve the exact 2D planar circumcenter, and retract to $S^2$ (giving `~1e-16 rad` accuracy). Replace objective-only `tie_eps` averaging with spatial-proximity deduplication around the unique strict minimizer (`||cand - best_cand|| <= 1e-12` and `ang <= best_ang + 1e-14`), or run exact active-support refinement on the $\le 3$ boundary points.

---

### `[P1-2]` `ivn/mua_drawpath_qc.py:254-344` — `_segment_segment_distance_3d` cancellation & `max(1.0, a*c)` floor cause `1.02e-4 mm` distance overestimate, `6.00e-5 mm` `SE(3)` drift, and FALSE `PASS` on colliding perpendicular shafts

- **Root Cause:**
  1. `denom = a * c - b * b` (L271), `s_n = b * e - c * d` (L281), and `t_n = a * e - b * d` (L283) lose `10–14` decimal digits when `sin(theta) ~ 1e-7..1e-5 rad`, misplacing interior `(sc, tc)` by millimeters or jumping discontinuously across `denom <= eps_det` (L274). Because any suboptimal `(sc, tc)` evaluates a distance strictly larger than the true minimum, the error is **always a non-conservative overestimate** of driver clearance.
  2. `eps_det = 1.0e-14 * max(1.0, a * c)` (L273) imposes an unscaled `1.0` floor, forcing even **90° orthogonal crossing segments** with $L_0 L_1 \le 10^{-7}$ ($L \le 3.16\times 10^{-4}\text{ mm}$) into the parallel branch where endpoint projections miss the interior `0.0 mm` intersection by `0.5 * L`.
- **Repro:**
  - **Non-conservative FALSE `PASS` on true collision:** Two valid 90° orthogonal intersecting sites `P1((-1.5e-4, 0, 0), (1, 0, 0), angle=0, collar=0, r_plat=1e-5, r_screw=5e-5, driver_len=3e-4)` and `P2((0, -1.5e-4, 0), (0, 1, 0), ..., r_screw=5e-5, driver_len=3e-4)` with `min_screw_driver_clearance_mm = 0.0` intersect at `(0, 0, 0)` (**expected:** `seg_d = 0.0`, `min_driver_cylinder_clearance_mm = -1.0e-4 mm`, `FAIL (DRIVER_ACCESS_CONFLICT)`). **Actual:** **`status="PASS"`, `min_driver_cylinder_clearance_mm = +5.000e-5 mm`, `failure_reasons=()`**.
  - **Realistic clinical `L = 40 mm` `SE(3) 1000 mm` drift (`seed=7` base rotation, `seeds=1000..1031` `32x SE(3)`):** Two `L = 40 mm` shafts (`theta = 4e-6 rad`, `r_screw = 1.0 mm`) offset axially by `10 mm` and intersecting at `z = 25 mm` (`s = 25`, `t = 15`, expected `drv_clear = -2.000000 mm` invariant `< 1e-11`): **actual** ranges from `-1.999999999773` to `-1.999940000000` -> **`max_SE3_drift = 6.000e-5 mm`** (`6,000,000x` above `1e-11`).
  - **Fuzz (`seed=2026`, `5000` pairs vs exact cross-product oracle):** `624/1000` near-parallel (`L = 5..50 mm`) and `822/1000` near-antiparallel pairs exceed `1e-11 mm`, up to **`4.971e-5 mm`** (`L=41.14/45.79 mm`, `sin_th=9.67e-6`) and **`1.016e-4 mm`** (`L=43.20/41.26 mm`, `sin_th=1.03e-5`), and **`4.50e-4 mm`** at `L = 10000 mm` (`_MAX_GEOM_MM`).
- **Fix:** Compute interior line parameters using the cancellation-free unit cross-product basis `c = np.cross(d0, d1)`, `sin_th = hypot(*c)`: for `sin_th > 1e-15`, set `n_hat = c / sin_th`, `e0 = cross(d1, n_hat)`, `e1 = cross(d0, n_hat)`, `s = -dot(w, e0) / dot(d0, e0)`, `t = dot(w, e1) / dot(d1, e1)`, evaluate if `0 <= s <= len0` and `0 <= t <= len1`, and take the exact minimum across that interior candidate plus all 4 endpoint-endpoint and 4 endpoint-segment boundary projections (removing `a*c - b*b` and the `max(1.0, a*c)` floor).

---

### `[P1-3]` `ivn/mua_drawpath_qc.py:959,1093`, `slicer/ImplantVN/ImplantVNLib/logic/mua_drawpath_step.py:195` — Duplicate `site_id` checks use `NFC` instead of `NFKC`, allowing compatibility-equivalent duplicate IDs to `PASS`

- **Root Cause:** `evaluate_mua_drawpath_qc` (L1093), `MuaDrawPathQC.validate` (L959), and `mua_drawpath_diagnostics` (L195) normalize `site_id` with `unicodedata.normalize("NFC", ...)` only, missing `NFKC` compatibility duplicates (and Unicode dash variants).
- **Repro:** Each pair passes `evaluate_mua_drawpath_qc`, `MuaDrawPathQC.validate`, and `mua_drawpath_diagnostics` with **`status="PASS"`** (expected `MuaDrawPathError` / `MuaDrawPathStepError`):
  - `("IMP-1", "IMP-\uff11")` (fullwidth digit `１`, `NFKC` identical)
  - `("IMP-2", "IMP-\u00b2")` (superscript `²`, `NFKC` identical)
  - `("fi-1", "\ufb01-1")` (Latin ligature `ﬁ`, `NFKC` identical)
  - `("IMP-A", "\uff29\uff2d\uff30-\uff21")` (fullwidth Latin, `NFKC` identical)
  - `("IMP-1", "IMP\u20101")` (Unicode hyphen `U+2010` vs ASCII `-`)
- **Fix:** Normalize with `unicodedata.normalize("NFKC", sid)` (plus dash folding matching `ivn/phi_f06_guard.py:_DASH_MAP`) identically in all three locations.

---

## 3. Non-Blocking Findings (`P2: 5 | P3: 2`)

- **`[P2-1]` `ivn/mua_drawpath_qc.py:60-65, 100, 123` — `_REAL_SCALAR_TYPES` rejects every concrete NumPy real scalar (`np.float64`, `np.float32`, `np.int64`, `tuple(np.ndarray)`):**
  - `_REAL_SCALAR_TYPES = (int, float, np.integer, np.floating)` combined with `type(value) not in _REAL_SCALAR_TYPES` checks exact type identity against abstract base classes, so `np.float64(1.0)`, `np.float32(1.0)`, `np.int64(1)`, `np.int32(1)`, `np.uint16(1)`, and `tuple(np.array([1.0, 2.0, 3.0]))` all raise `MuaDrawPathError: expected built-in int/float or NumPy real scalar` (contradicting the documented contract and error message).
  - **Fix:** Check `type(value) in (int, float) or (isinstance(value, (np.integer, np.floating)) and type(value).__module__ == "numpy")` (works cleanly on both NumPy 1.26 and 2.5 while still blocking custom scalar subclasses).

- **`[P2-2]` `ivn/mua_drawpath_qc.py:54, 794, 991, 1032`, `slicer/ImplantVN/ImplantVNLib/logic/mua_drawpath_step.py:77, 270, 317` — Valid `MuaSiteSpec` coordinates near `_MAX_COORD_MM = 1e5` crash `MuaDrawPathQC.validate()` and `mua_drawpath_diagnostics()`:**
  - `MuaSiteSpec` accepts `|implant_platform_lps| <= 1e5` and `mua_collar_height_mm <= 1e4`, yet derived `mua_platforms_lps` and distance metrics are checked against `max_abs = 1e5`. Repro: `S1((1e5, 0, 0), (1, 0, 0), collar=2.0)` crashes on `mua_platforms_lps[0][0] = 100002.0`; `S1((-6e4, 0, 0))` + `S2((6e4, 0, 0))` crashes on `min_inter_mua_edge_clearance_mm = 119996.0`.
  - **Fix:** Bound derived platforms by `_MAX_COORD_MM + _MAX_GEOM_MM` and pairwise distance/span/step/clearance metrics by `4.0 * (_MAX_COORD_MM + _MAX_GEOM_MM)` in both core and step validator.

- **`[P2-3]` `ivn/mua_drawpath_qc.py:94, 117` — `isinstance(value, np.ndarray)` permits 0-d `np.ndarray` subclass (`EvilArr`) and invokes `.item()`:**
  - Unlike `_extract_3_items:152` (`type(raw) is np.ndarray`), `_strict_real:94` and `_strict_unbounded_real:117` use `isinstance(value, np.ndarray)`. Repro: `np.asarray(1.0).view(EvilArr)` bypasses type hardening and executes `EvilArr.item()`.
  - **Fix:** Use `type(value) is np.ndarray` at L94 and L117.

- **`[P2-4]` `ivn/mua_drawpath_qc.py:1011`, `slicer/ImplantVN/ImplantVNLib/logic/mua_drawpath_step.py:22, 247, 293-295` — Loose `1e-7` draw-path tamper tolerance & private-helper monkeypatch gap in chairside wrapper:**
  - (a) Tampering `optimal_draw_path_lps` to `(9e-8, 0.0, sqrt(1 - 8.1e-15))` when `preferred_draw_path_lps = (0.0, 0.0, 1.0)` passes both `validate()` (`L1011`) and `mua_drawpath_diagnostics()` (`L293`) and emits the tampered `got_d` (`L295`) instead of `exp_d`.
  - (b) `mua_drawpath_step.py:247` calls `ivn.mua_drawpath_qc._compute_mua_geometry_and_verdict`, which dynamically resolves `_segment_segment_distance_3d` (etc.) in `ivn.mua_drawpath_qc.__dict__`. Repro: patching `MuaDrawPathQC.validate` + `ivn.mua_drawpath_qc._segment_segment_distance_3d` allows a forged `PASS` (`drv_clear = 97.8 mm`) on a `DRIVER_ACCESS_CONFLICT` case through `mua_drawpath_diagnostics()`.
  - **Fix:** Tighten draw-path verification tolerance to `1e-11` (`1e-12` for explicit `preferred_draw_path_lps`) and emit `list(exp_d)`; mirror or freeze geometry helper references locally inside `mua_drawpath_step.py` (as in `guide_shrinkage_step.py`).

- **`[P2-5]` `ivn/mua_drawpath_qc.py:385-420` — `O(m^4)` pure-Python loop takes `14.13s` at the permitted upper bound `n = 64`:**
  - `C(64, 3) * 64 = 2.67M` Python `_unit_angle_rad` calls run 4x across `evaluate_mua_drawpath_qc` (`7.10s`) + `mua_drawpath_diagnostics` (`7.03s`) = `14.13s` on Python 3.14 (likely `20s+` on PythonSlicer 3.9).
  - **Fix:** Vectorize candidate scoring in NumPy (or use an `O(m)`/`O(m^2)` spherical enclosing-cap algorithm with exact boundary verification).

- **`[P3-1]` `slicer/ImplantVN/ImplantVNLib/logic/mua_drawpath_step.py:108` — `isinstance(review_graph, ReviewGraph)` accepts subclasses:**
  - Zero PHI/mutation impact since `review_graph` is never read or mutated; change to `type(review_graph) is ReviewGraph` to match repo dataclass hygiene (`AUDIT_V2123 P3-1`).

- **`[P3-2]` `ivn/mua_drawpath_qc.py:79` vs `slicer/ImplantVN/ImplantVNLib/logic/mua_drawpath_step.py:389` — `allow_iso_utc` mismatch between core and diagnostics:**
  - Core `_clean_id` calls `validate_clean_identifier(..., allow_iso_utc=False)` while step calls `validate_clean_nested_payload(payload)` (`allow_iso_utc=True` default). Thus `"2026-12-17T00:00:00+07:00"` and `"2026-02-30T00:00:00Z"` are accepted by `evaluate_mua_drawpath_qc` then fail closed (`INVALID_ISO_UTC_TIMESTAMP`) in `mua_drawpath_diagnostics`. Pass `allow_iso_utc=False` consistently.

---

## 4. Verdict

**`VERDICT: FAIL`** (`P0: 0 | P1: 3 | P2: 5 | P3: 2`) — Do **NOT** merge `V2-141` (`b54979e` against `main @ 0cb110f`) until **`P1-1`** (spherical-cap `tie_eps` SE(3) jump/verdict flip & small-cone cancellation), **`P1-2`** (`_segment_segment_distance_3d` cancellation & `max(1.0, a*c)` false `PASS` on colliding shafts), and **`P1-3`** (`NFKC` duplicate `site_id` bypass) — plus ideally `P2-1..P2-5` — are fixed and re-audited (including Lead's `PythonSlicer 3.9.10` + `real_lower`/`real_upper` run).
