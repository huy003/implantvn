VERDICT: FAIL

# Independent Adversarial Audit — `AUDIT-V2132` (`V2-132`)

- **Audited Commit SHA:** `6fad180`
- **Main Base SHA:** `0cb110f`
- **Branch / Worktree:** `team/AUDIT-V2132` (`/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2132`)
- **Finding Counts:** `P0: 1 | P1: 5 | P2: 4 | P3: 1`
- **Verification Level:** Headless CLI sandbox (`python3 3.14.6`, strictly read-only on code); `PythonSlicer 3.9.10` + external `real_lower`/`real_upper` bundles + `git` checks deferred to Lead outside sandbox.

---

## 1. Gates, Scope & Verified Clean Properties (PASS)

- **Audited V2-132 files (4 NEW files):** `ivn/asc_emergence_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/asc_emergence_step.py`, `tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py`, `outputs/agent_mailbox/to_claude/V2-132_DONE.md`.
- **Static & Gate Checks:**
  - `PYTHONPATH=".:slicer/ImplantVN" python3 -m pytest -q tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py`: **`10 passed, 1 skipped`** (`test_11` skips external bundle path in sandbox).
  - `python3 scripts/check_portability.py ivn slicer scripts`: **`OK: 0 portability violations found.`**
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts`: **`Windows readiness: 272 files, 0 findings (advisory)`**.
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`): **`AST_39_OK`** on all 3 `.py` files.
  - `check_wp_gate.validate_wp_gate("V2-132")`: **`ok=True, errs=[]`**.
  - Zero legacy ortho branding across all 4 files; zero `re` imports / regex duplication in `ivn/asc_emergence_qc.py` and `asc_emergence_step.py` (canonical `ivn.phi_f06_guard` reuse).
- **Verified Hardening & Invariants:**
  - Zero hardcoded clinical defaults (`AscImplantSiteSpec` / `AscEmergenceThresholds` require all explicit limits).
  - Step mirror tamper resistance: **`43/43`** field-level tampering attacks (including forged `PASS`, `EvilStr`, `EvilFloat`, `EvilInt`, `EvilTuple`, `@property` subclass shadowing, governance overrides, extra `__dict__` keys) rejected even with `AscEmergenceQC.validate` monkeypatched to a no-op.
  - Canonical PHI / 47-tag DICOM PS3.15 / F06 zero-echo: **`0` bypasses, `0` echo/`__cause__` leaks** across `31x3` adversarial probes + test suite; clean Vietnamese (`"Hàm dưới: răng 46"`, `"Hàm trên: răng 11"`, `"Răng 46 - mão toàn sứ"`, `"Hàm dưới: răng 46 (ASC)"`) passes cleanly across `site_id`, `case_id`, and `case_tag`.
  - Norm & numeric safety: `1e200` direction vectors exact (`<1e-13`), `1e-320` subnormal direction vectors cleanly fail-closed (`AscEmergenceQCError`), read-only NumPy arrays non-mutating, exotic types (`complex`, `Decimal`, `Fraction`, `0D bool`, `1e308`, ragged lists) cleanly fail-closed.
  - Mesh vertex/face/cyclic-winding permutation invariance (`10x` random permutations on incisor, concavity, domed cylinder): `max_diff <= 2.665e-15`.
  - `ReviewGraph` 100% immutable; scale-aware ULP boundary (`1e-9 * max(1, |thr|)`) exact on clean flat-cap geometries.

---

## 2. Blocking Findings (`1 P0`, `5 P1`)

### `[P0-1]` `ivn/asc_emergence_qc.py:1536-1600, 1653-1724` — Exit-cap sagitta & infinite tangent-plane clipping fundamentally breaks continuous wall thickness: inverted monotonicity on `generate_virtual_crown` & spheres, `0.249 mm` flip on identical `0°` bore, FALSE-PASS on `0.20 mm` thin concave walls / perforated roofs, and `0.0 mm` collapse on steep (`>75.5°`) exits

- **Root Cause:** `_estimate_aperture_sagitta` (`L1552, 1581-1599`) clips triangles to an arbitrary `(e1_hat, e2_hat)`-aligned square `[-2*R_bore, 2*R_bore]^2`, skips polygon vertices with `hypot(vx, vy) > 2*R_bore`, and caps `delta_exit` at `min(max_drop, 0.5*R_bore, 0.25*channel_len)`. `_compute_continuous_min_wall_thickness` (`L1665, 1684-1712`) then clips every face satisfying `(align_ex >= cos(35°)) & (face_normals_bore[:, 2] > 0.25)` against the **infinite** shifted exit tangent plane `(q - P_out)·n_ex <= -delta_exit`.
- **Repro & Evidence (4 distinct failure modes from one broken mechanism):**
  1. **Inverted clinical monotonicity on repo's own `generate_virtual_crown` & smooth spheres (`L1552, 1581-1599, 1709-1712`):**
     On curved occlusal crowns (`generate_virtual_crown`), clipping the occlusal dome at `z <= s_out - delta_exit` leaves the occlusal roof itself (`nz = 0.9922`, `fid=169`) starting near `r ≈ 2*R_bore` (or `sqrt(2)*R_bore` when square-corner vertices exceed `r_probe`), so `min_wall_thickness_mm` measures the artificial cap cut (`~R_bore` or `(sqrt(2)-1)*R_bore`) instead of the actual lateral restorative wall (`3–9 mm`).
     - **Wider crown falsely reports THINNER wall & FAILS** (`VirtualCrownSpec(site_fdi=46, center_lps=(0,0,4.75), axis_lps=(0,0,-1), height_mm=9.5)`, `platform=(0,0,0)`, `piv=1.2`, `R_bore=1.0`, `asc=0°`, `min_wall_thr=0.8`):
       - `8.0x8.0 mm` (true lateral wall `~3.0 mm`): actual **`0.8856 mm (PASS)`**
       - `14.0x14.0 mm` (true lateral wall `~6.0 mm`): actual **`0.7678 mm (FAIL)`**
       - `20.0x20.0 mm` (true lateral wall `~9.0 mm`): actual **`0.4143 mm (FAIL)`** (`(sqrt(2)-1)*1.0`)
     - **Safer smaller bore falsely reports THINNER wall & FAILS** (`VirtualCrownSpec(site_fdi=11, buccolingual_mm=7.4, mesiodistal_mm=8.0, height_mm=9.5)` — the exact crown geometry of `test_11`!, `piv=1.2`, `asc=0°`, `min_wall_thr=0.8`):
       - `R_bore=0.40 mm` (true wall `~3.30 mm`): actual **`0.1873 mm (FAIL)`**
       - `R_bore=0.80 mm` (true wall `~2.90 mm`): actual **`0.7290 mm (FAIL)`**
       - `R_bore=0.95 mm` (value in `test_11`): actual **`0.8975 mm (PASS)`**
       - `R_bore=1.50 mm` (larger bore, true wall `~2.20 mm`): actual **`1.4741 mm (PASS)`**
     - **Normal thick molar (`VirtualCrown FDI-46`, `9.5x10.5 mm`, true lateral wall `>2.5 mm`)** with `imp_tilt=12°, asc=0°, piv=1.2, R_bore=1.0`: actual **`FAIL` (`min_wall=0.6241 mm < 0.8 mm`)**.
     - **Analytical sphere (`R=5.0`, center `(0,0,5)`, pivot `(0,0,5)`, `asc=0°`)**: `R_bore=0.5 -> 0.4979 mm (FAIL)` vs `R_bore=1.0 -> 0.9957 mm (PASS)` vs `R_bore=1.5 -> 1.1177 mm (PASS)`.
  2. **FALSE-PASS on `0.20 mm` thin concave palatal wall & perforated frustum roof:**
     - Extruded sagittal profile `prof_conc = [(-3.5,0),(3.5,0),(3.5,9.0),(1.2,8.437),(-0.5,7.818),(-1.2,7.80),(-3.5,6.19)]` (`x in [-3.5,3.5]`), `piv=1.0, R_bore=1.0, is_esthetic_zone=False, min_wall_thr=0.8`. Exit at `(0,0,8.0)` on 20° plane; palatal concavity sits at `(y=-1.2, z=7.80)` (inside bore slab `[1.0, 8.0]`, **true radial wall = `0.200000 mm < 0.8 mm` -> MUST FAIL `RESTORATIVE_WALL_TOO_THIN`**). Because its faces lie on the air side of the exit tangent plane and align within 35° of `exit_nrm`, they are 100% erased: actual **`status="PASS"`, `min_wall_thickness_mm=0.905257 mm`, `failure_reasons=()`**.
     - Tapered 20° frustum crown (`r_bot=r_mid=3.5, r_top=0.5 < R_bore=1.0, z_mid=8.908, z_top=10.0`, `n=48`): bore cylinder (`R=1.0`) perforates the roof at `z=9.818 mm` (**true wall = `0.0 mm`**), yet `delta_exit=0.5 mm` clips roof to `z<=9.5`: actual **`status="PASS"`, `min_wall_thickness_mm=0.869618 mm`, `failure_reasons=()`**.
  3. **`0.249 mm` `PASS <-> FAIL` flip on IDENTICAL `0°` physical bore (`L1581-1596`):**
     - Domed cylinder (`r=3.5, z0=0, z_cyl=7.0, dome_h=2.0, n_th=36, n_ring=8`), `asc_angle_deg=0.0, R_bore=1.0, min_wall_thr=0.8`. Rotating the unused `asc_tilt_direction_lps` from `(1, 0, 0)` (`0°`) to `(cos 15°, sin 15°, 0)` (`15°`) changes **nothing** about the physical bore, yet flips actual `min_wall_thickness_mm` from **`0.992392 mm (PASS)`** to **`0.743343 mm (FAIL)`** (`diff = 0.249049 mm`, expected `0.0 mm`).
  4. **Steep exit (`cos_exit <= 0.25`) collapses wall to `0.0 mm` (`L1685`):**
     - Extruded crown `prof_steep = [(-3.5,0),(3.5,0),(3.5,10),(0.8502,10),(-0.8502,2.0),(-3.5,2.0)]` (exit face at 78°, `nz=0.2079 <= 0.25`, `R_bore=0.1 mm`, lateral walls `3.5 mm` away): hardcoded `& (face_normals_bore[:, 2] > 0.25)` leaves the exit face itself unclipped, collapsing actual `min_wall_thickness_mm` to **`0.0 mm (FAIL)`**.
- **Required Fix:** Replace the `[-2*R_bore, 2*R_bore]^2` sagitta heuristic and global infinite tangent-plane clip with exact cylindrical-bore exit/entry aperture intersection (e.g., exact bore-cylinder `{r <= R_bore}` exit profile `s_exit(theta)` and topological exclusion of ONLY the pierced aperture region inside/tangent to the bore rim, measuring continuous minimum lateral distance across all non-aperture crown faces over `[s_in(theta), s_exit(theta)]`, independent of `(e1_hat, e2_hat)` azimuth and without hardcoded `nz > 0.25`).

---

### `[P1-1]` `ivn/asc_emergence_qc.py:1602-1632` — `_has_coronal_screwdriver_obstruction` FALSE-FAILS normal concave molar occlusal fossae AND FALSE-PASSES solid overhanging roofs blocking 85% of screwdriver on sloped exits

- **Root Cause:**
  1. `L1619-1631` flags ANY triangle coronal to `s_clear` and `0.25 * R_bore` outside the exit plane within `r < R_bore` without checking face normal orientation (`n_z < 0`) or solid-over-air re-entry. Upward-facing concave occlusal fossa slopes around a central pit (`> 0.25 * R_bore` deep — shallower than normal human molar anatomy) are misclassified as overhanging obstructions.
  2. `L1613` sets `s_clear = s_out + bore_radius_mm * tan_exit + 1e-4` globally across the entire cylinder cross-section, creating a blind zone `[s_out, s_out + R_bore * tan_exit]` on the lower side of oblique exits where overhanging roofs blocking the screwdriver are skipped.
- **Repro & Evidence:**
  - **FALSE-FAIL on open concave molar fossa (ZERO overhang):** `prof_molar = [(-4,0),(4,0),(4,9),(1.4,9),(0.4,8),(-0.4,8),(-1.4,9),(-4,9)]` (`x in [-4,4]`), `piv=1.0, R_bore=1.2, is_esthetic_zone=False` (all occlusal faces have `nz > 0`; unobstructed exit at `z=8.0`). Expected: **`PASS` (`exits=True`, `wall ~ 2.8 mm`)**. Actual: **`FAIL`, `channel_exits_crown=False`, `failure_reasons=('CHANNEL_BLIND_OR_NO_EXIT',)`**.
  - **FALSE-PASS on solid overhang blocking 85% of screwdriver on 60° exit:** `prof_ovh = [(-3.5,0),(3.5,0),(3.5,7.5),(1.443,7.5),(-1.5,2.402),(-2.8,2.402),(-2.8,5.5),(-0.15,5.5),(-0.15,6.5),(-3.5,6.5)]` (`x in [-3.5,3.5]`), `piv=0.5, R_bore=1.0, is_esthetic_zone=False`. Bore exits 60° slope at `s_out=5.0004`, while solid overhanging roof at `y in [-3.5,-0.15], z in [5.5,6.5]` blocks `r in [0.15, 1.0]` (`85%` of screwdriver) `< s_clear = 6.732 mm`. Expected: **`FAIL` (`CHANNEL_BLIND_OR_NO_EXIT`)**. Actual: **`status="PASS"`, `channel_exits_crown=True`, `failure_reasons=()`**.
- **Required Fix:** Detect overhanging obstructions strictly via downward-facing underside faces (`face_normals_bore[:, 2] < -1e-9`) or exact bore-cylinder ray/interval re-entry above the local exit surface (removing the global `R_bore * tan_exit` vertical blind shift).

---

### `[P1-2]` `ivn/asc_emergence_qc.py:1784-1833` — `_compute_facial_incisal_margin_mm` hard 45° `is_fac_wall` cutoff picks the gingival/cervical collar instead of the incisal edge on beveled labial crowns (FALSE-PASS `6.00 mm` vs true `1.30 mm`)

- **Root Cause:** `L1793` defines `is_fac_wall = (cf_val > float(cos_cor_all[fid])) and (cf_val > 1.0e-6)` (45° cutoff) and `L1823` takes `facial_wall_pts` whenever non-empty. When a crown has a vertical labial cervical collar (`cos_fac = 1.0`) below a >45°-beveled labial surface (`cos_fac < cos_cor`), `facial_wall_pts` contains ONLY the cervical collar at the gingival base, ignoring the actual facial-incisal line angle at the top of the crown.
- **Repro & Evidence:** `prof_bevel = [(-4,0),(4,0),(4,1.5),(0.3,5.0),(-3.5,5.0),(-4,2.0)]` (`x in [-4,4]`), `platform_lps=(0,-1.6,0)`, `piv=0.5, R_bore=0.6, is_esthetic_zone=True`, thresholds `min_facial_margin_from_incisal_mm=2.0, min_ceramic_wall_thickness_mm=0.8, min_channel_length_mm=3.0`. Bore exits flat incisal table at `(0,-1.6,5.0)`; true distance from bore rim (`y=-1.0`) to facial-incisal edge `(0.3, 5.0)` is **`1.300000 mm < 2.0 mm` (MUST FAIL `FACIAL_ESTHETIC_EXIT_VIOLATION`)**. Actual: picks cervical corner `(y=4.0, z=1.5)` and returns **`status="PASS"`, `facial_incisal_margin_mm=6.003787 mm`, `failure_reasons=()`**.
- **Required Fix:** Locate the facial-incisal crest continuously from the sagittal crown contour (e.g., coronal-most edge/corner bounding the facial contour) rather than filtering facets by a discontinuous `cos_fac > |cos_cor|` 45° step.

---

### `[P1-3]` `ivn/asc_emergence_qc.py:1271-1305` — SoS centerline tie-sort bug (`-1 < +1`) aborts ray tracing on apical concave creases below pivot (`s < 0`) and breaks `SE(3) 1000 mm` invariance (`FAIL` at identity vs `31 PASS / 1 FAIL`)

- **Root Cause:** `_trace_bore_centerline_intervals` evaluates `s_hit` at unperturbed `(0, 0)` (`L1277, 1285`) and sorts ties via `crossings.sort(key=lambda item: (item[0], item[1]))` (`L1293`). Because `-1 < +1`, an exact tie where the perturbed SoS ray `(eps, eps^2)` exits (`+1`) and re-enters (`-1`) across a concave crease (even far apical to the pivot at `s < 0`!) sorts backwards as `(-1, +1)`, triggers `if sgn_en != -1 or sgn_ex != 1: return []` (`L1301-1302`), and kills the entire ray trace. Under `SE(3) 1000 mm`, 1-ULP rounding splits the tie non-deterministically.
- **Repro & Evidence:** `prof_notch = [(-3.5,-5),(3.5,-5),(3.5,10),(-3.5,10),(-3.5,-1),(0,-2),(-3.5,-3)]` (`x in [-3.5,3.5]`), `platform_lps=(0,0,0)`, `piv=2.0, R_bore=1.0` (solid `7x7x8 mm` crown above pivot `z=+2`, notch is 4 mm below pivot at `z=-2`; expected **`PASS`, `len=8.0 mm`, `wall=2.5 mm`**):
  - Identity: actual **`FAIL` (`CHANNEL_BLIND_OR_NO_EXIT`, `exits=False`, `len=None`, `wall=None`)**.
  - `32x SE(3) 1000 mm` (`np.random.default_rng(42)`, `_random_so3(1000+k)`): actual **`31 PASS / 1 FAIL`** (breaks `SE(3) 1000 mm` invariance).
- **Required Fix:** On near-ties in `s_hit`, compare crossings using exact `Fraction` Taylor expansion of the triangle plane at `(eps, eps^2)`: `(z(0,0), dz/dx, dz/dy)` so ordering matches the perturbed SoS ray `(eps, eps^2)` identically without tie inversion or 1-ULP sign flips.

---

### `[P1-4]` `ivn/asc_emergence_qc.py:1950-1955, 1650, 1669-1691` — Binary `has_entry_surf` threshold (`s_en >= -1e-9`) creates a `3.64 mm` `PASS <-> FAIL` cliff and breaks `SE(3) 1000 mm` invariance (`24 PASS / 8 FAIL`)

- **Root Cause:** On an angulated channel (`asc_angle_deg > 0`), `L1950` switches `has_entry_surf` discontinuously at `s_en = -1e-9`. At `s_en >= -1e-9`, the entry plane `z=0` is clipped out via `is_entry_cap_face` (`L1689, 1713`); at `s_en < -1e-9`, `is_entry_cap_face` is all `False`, so the tilted bore slab `[0, s_hi]` hits the flat entry base `z=0` at radial distance `piv_off / sin(asc_angle) ~ 1e-9 mm`, crashing `min_wall_thickness_mm` from `3.64 mm` to `0.00 mm`.
- **Repro & Evidence:** Closed box `[-8, 8]^2 x [0, 10]`, `asc_angle_deg=20.0, R_bore=1.0, is_esthetic_zone=False`, `min_wall_thr=0.8`:
  - `pivot_offset_coronal_mm = 0.0 mm`: **`PASS` (`min_wall = 3.6401 mm`)**
  - `pivot_offset_coronal_mm = 1e-8 mm` (10 nm above base): **`FAIL` (`min_wall = 0.0000 mm`)**
  - `pivot_offset_coronal_mm = 1e-9 * cos(20°) = 9.396926207859084e-10 mm` (`s_en = -1e-9`), `32x SE(3) 1000 mm` (`np.random.default_rng(12345)`, `_random_so3(6000+k)`): **`24 PASS (3.6401 mm)` / `8 FAIL (0.0000 mm)`** (`RESTORATIVE_WALL_TOO_THIN`).
- **Required Fix:** Handle entry/intaglio cap exclusion continuously relative to the cylindrical bore footprint `{r <= R_bore}` (not a binary `s_en >= -1e-9` centerline hairline cutoff).

---

### `[P1-5]` `slicer/ImplantVN/ImplantVNLib/logic/asc_emergence_step.py:475, 486-489` — Duplicate `site_id` check misses Unicode NFC/NFD, NFKC, dash-variant, and case-equivalent duplicates

- **Root Cause:** `asc_emergence_diagnostics` inserts raw `row["site_id"]` into `seen_site_ids` (`L487-489`). Because `ivn.phi_f06_guard.validate_clean_identifier` returns the original unnormalized `str` (`ivn/phi_f06_guard.py:494`), canonically and NFKC-equivalent identifiers bypass duplicate-site detection.
- **Repro & Evidence:** Passing two valid `AscEmergenceQC` records to `asc_emergence_diagnostics([q1, q2])` accepts all 6 duplicate pairs as `n_sites=2, overall_status="PASS"` (expected: `AscEmergenceStepError`):
  1. NFC vs NFD: `"mão_11"` vs `"ma\u0303o_11"`
  2. Fullwidth NFKC: `"IMP-11"` vs `"\uff29\uff2d\uff30-11"` (`"ＩＭＰ-11"`)
  3. Ligature NFKC: `"fi-11"` vs `"\ufb01-11"` (`"ﬁ-11"`)
  4. Superscript NFKC: `"Site2"` vs `"Site\u00b2"` (`"Site²"`)
  5. Unicode hyphen: `"IMP-11"` vs `"IMP\u201011"`
  6. Case duplicate: `"IMP-11"` vs `"imp-11"`
- **Required Fix:** Compute canonical dedup key via `unicodedata.normalize("NFKC", sid)` + Unicode dash normalization + `.casefold()` before membership check in `seen_site_ids`.

---

## 3. Non-Blocking Findings (`4 P2`, `1 P3`)

- **`[P2-1]` `ivn/asc_emergence_qc.py:1794, 2059` — Measured `facial_incisal_margin_mm` mutates when caller changes policy threshold `max_exit_facial_cos`:**
  - `is_pos_fac = cf_val > max(max_exit_facial_cos, 1.0e-6)` couples a physical measurement to a pass/fail threshold.
  - **Repro:** `prof_thr2 = [(-3,0),(3,0),(1.0,1.8),(-2.5,2.5)]`, `platform_lps=(0,-1.0,0), piv=0.2, R_bore=0.3, is_esthetic_zone=False`: changing ONLY `thresholds.max_exit_facial_cos` from `0.10` to `0.30` shifts measured `facial_incisal_margin_mm` from **`1.229706 mm`** to **`1.739608 mm`** (`diff = 0.509902 mm`).
  - **Fix:** Decouple `_compute_facial_incisal_margin_mm` from `thresholds.max_exit_facial_cos`.
- **`[P2-2]` `ivn/asc_emergence_qc.py:777-791, 834-845`; `asc_emergence_step.py:328-348, 388-396` — Loose `ray_scale` tolerance (`1e-5`/`1e-6 * |piv|`) and missing closed-manifold Euler/parity checks accept forged `AscEmergenceQC` records:**
  - **Repro 1:** `dataclasses.replace(qc_ok, platform_lps=(1e10,0,0), pivot_lps=(1e10,0,1.5), exit_point_lps=(1e10+50000.0,0,-5000.0))` (**50,000 mm off bore centerline** and **5,000 mm behind pivot**) passes BOTH `AscEmergenceQC.validate()` and `asc_emergence_diagnostics()` as `PASS`.
  - **Repro 2:** `dataclasses.replace(qc_ok, n_welded_vertices=100, n_crown_faces=5)` (odd face count violates closed 2-manifold identities `3F = 2E` and `F >= 2V - 4`) passes BOTH validators.
  - **Fix:** Tighten `ray_scale` tolerance to `1e-11 * ray_scale` with explicit `s_ray >= ch_len - 1e-6 * max(1.0, ch_len)` and `s_ray > 0`, and enforce `n_cf % 2 == 0` and `n_cf >= 2 * n_wv - 4` when `mesh_topology_valid=True`.
- **`[P2-3]` `ivn/asc_emergence_qc.py:1831` — Oblique exit `facial_incisal_margin_mm` subtracts circular `R_bore` instead of elliptical exit-rim / cylindrical-shaft clearance (`R_bore / cos_exit`):**
  - **Repro:** On `test_01` (`qc_20`, `20°` palatal ASC, `R_bore=0.9 mm`, `cos_exit=0.5578`), the bore cylinder actually intersects the incisal table `z=10.0` at `y=+0.3215 mm` (`1.4785 mm < 1.5 mm` from facial-incisal edge `(1.8, 10.0)`), yet `hypot(f_fi - f_exit, c_fi - c_exit) - 0.9` reports `1.6431 mm` (`PASS`).
  - **Fix:** Account for the true cylindrical bore / oblique elliptical exit footprint when computing clearance to the facial-incisal crest.
- **`[P2-4]` `ivn/asc_emergence_qc.py:1649-1651` — Fixed `_CAP_EPS_MM = 1e-6` underflows float64 ULP at large allowed coordinates (`>= 1e11 mm`, domain allows `1e50 mm`):**
  - **Repro:** Closed box scaled to `1e20 mm` yields `s_out - 1e-6 == s_out`, leaving top cap unclipped and collapsing valid `min_wall_thickness_mm` to **`0.0 mm` (`FAIL`)**.
  - **Fix:** Scale `eps_s` with `max(_CAP_EPS_MM, 1e-11 * max(1.0, abs(s_out), abs(s_in)))` or cap crown span to `_MAX_DIM_MM`.
- **`[P3-1]` `slicer/ImplantVN/ImplantVNLib/logic/asc_emergence_step.py:466, 497-499` — `blocking_reasons` order depends on `qc_results` permutation, and `review_graph` accepts `ReviewGraph` subclasses via `isinstance`:**
  - **Repro:** `asc_emergence_diagnostics([q_thin, q_ang])["blocking_reasons"]` is `['RESTORATIVE_WALL_TOO_THIN', 'ASC_ANGLE_EXCEEDED']` vs `['ASC_ANGLE_EXCEEDED', 'RESTORATIVE_WALL_TOO_THIN']` for `[q_ang, q_thin]`; `class _FakeReviewGraph(ReviewGraph): pass` is accepted at `L466`.
  - **Fix:** Emit `blocking_reasons` in canonical `ASC_FAILURE_REASONS_ORDER` and check `type(review_graph) is not ReviewGraph`.
