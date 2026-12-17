VERDICT: FAIL
Audited Commit SHA: a8597676
P0: 1 | P1: 2 | P2: 0 | P3: 0

# AUDIT-V2132R4 — V2-132 R5 Cross-Ecosystem Delta Sign-Off

Hold sign-off on `team/V2-132` @ `a8597676` (`HEAD` `43fdf467`, clean `git merge-tree` against `main` `93f4fd35` -> `6e143a8c`). All exact `AUDIT_V2132R3` repros (`P0-1`, `P1-1`, `P2-1`) and `61/61` tests pass on both `.venv 3.14.6` and headless `PythonSlicer 3.9.10`, and `P2-1` (`#134 V2-138 ReviewGraph`) is fully closed. However, independent adversarial probing exposes one residual P0 oblique far-lip thin-wall blind spot and two P1 geometry defects (one palatal-higher crest inversion and one R5 roof-stitching `0.01°` false-fail cliff), identically reproducible on both runtimes across `0`, `1000`, and `5000 mm` `SE(3)` poses.

## Open Findings (Both Runtimes: `.venv 3.14.6` & `PythonSlicer 3.9.10`, `SE(3) 0/1000/5000 mm`)

### P0-1 — Oblique-bore far-lip paper-thin ceramic wall (`0.005–0.18 mm`) above `s_out` bypassed (`ivn/asc_emergence_qc.py:1959-2019`)
R5 lines `1959-1965` only flag exposed `exit_opening` edges with `r <= bore_radius_mm + radial_tol` (`0.0 mm` perforation), while lines `1969-2019` still clip all lateral walls and residual cap edges to `s <= s_out`. On an oblique bore (`α > 0`), the far lip remains inside solid ceramic up to `s_out + R_bore * tan(α)` (`+0.466 mm` at `α=25°, R_bore=1.0`). Once a shoulder clears `R_bore` by even `5–6 μm`, line `1964` does not fire, line `2015` clips the shoulder edge away (`s_sh > s_out`), and line `1981` measures the flared wall at `s = s_out`, overestimating paper-thin porcelain by up to `250x` and flipping `FAIL -> PASS`.
- **Repro (`0`, `1000`, `5000 mm`, `R_bore=1.0, min_wall=0.8`):** Extrude `prof_xz = [(-5,0),(4,0),(4,z_knee),(x_sh,6.0),(-5,6.0)]` (`half_y=4.0, z_knee=6-(4-x_sh)*tan(β)`), `piv_z=1.0, piv_x=-5*tan(α), asc_tilt=(1,0,0)`:
  - `β=46°, α=25°, x_sh=1.11` (true radial wall **`0.0060 mm`**) -> **`PASS 1.228065 mm`**
  - `β=46°, α=25°, x_sh=1.15` (true radial wall **`0.0423 mm`**) -> **`PASS 1.308356 mm`**
  - `β=46°, α=25°, x_sh=1.30` (true radial wall **`0.1782 mm`**) -> **`PASS 1.609446 mm`**
  - `β=35°, α=25°, x_sh=1.15` (true radial wall **`0.0423 mm`**) -> **`PASS 1.944322 mm`**
  - `β=44°, α=24°, x_sh=1.10` (true radial wall **`0.0049 mm`**) -> **`PASS 1.234150 mm`**
  - `β=60°, α=25°, x_sh=1.15` (true radial wall **`0.0423 mm`**) -> **`FAIL 0.736350 mm`** (`17x` overestimate)
- **Fix:** Update `min_radial` from every exposed (non-seam) boundary edge of `exit_opening` clipped only to `s >= s_in` (not only `r <= R_bore`), and bound lateral wall faces above `s_in` by the oblique exit surface/half-space rather than cutting the ceramic sleeve off at `s = s_out`.

### P1-1 — Palatal-higher / premolar (`> 6°`) crowns invert palatal vs. facial crest (`ivn/asc_emergence_qc.py:2104-2133`)
`_compute_facial_incisal_margin_mm` takes the upper convex hull (bridging occlusal fossae/shelves), starts at the global summit `argmax(c)` with `previous = 0.0`, and stops on any step `> _MAX_ROOF_TURN (6.0°)`. Whenever a palatal cusp or margin sits `> 6°` above the facial edge, the walk halts at the **palatal** cusp (`crest = 0`), passing blatant facial exits and failing safe palatal exits.
- **Repro (`0`, `1000`, `5000 mm`, `R_bore=0.5, piv=1.0, α=0°, is_esthetic=True, min_facial_margin=2.0, min_wall=0.4`):**
  - `B1a` (`prof_yz=[(-3.5,0),(3.5,0),(3.5,5.0),(0.0,5.0),(-3.5,6.0)]`, `max_exit_facial_cos=0.1`, `platform=(0,2.4,0)`, true margin `0.60 mm`, `cos=0.0`) -> **`PASS 5.400000 mm`** (false PASS).
  - `B1b` premolar (`prof_yz=[(-3.5,0),(3.5,0),(3.5,5.2),(1.5,5.2),(0.0,4.8),(-2.0,4.8),(-3.5,6.0)]`, `max_exit_facial_cos=0.1`): facial bore `platform=(0,2.4,0)` (`0.60 mm` from buccal edge, `cos=0.0`) -> **`PASS 5.400000 mm`**; safe palatal bore `platform=(0,-1.5,0)` (`4.50 mm` from buccal edge, `cos=0.0`) -> **`FAIL 1.500000 mm`** (`FACIAL_ESTHETIC_EXIT_VIOLATION`, false FAIL).
  - `B1c` convex `6.5°` roof (`prof_yz=[(-3.5,0),(3.5,0),(3.5,5.0),(-3.5,5.80)]`, `max_exit_facial_cos=0.15`, `platform=(0,2.4,0)`, true margin `0.60 mm`) -> **`PASS 5.400000 mm`**.
- **Fix:** Locate the facial-incisal/buccal-cusp crest from the facial contour (walking upward from the facial wall to the facial crest rather than downhill from a taller palatal summit across a bridged hull).

### P1-2 — R5 `heights >= top - 1e-11` roof stitching causes `0.01°` false-fail cliff on palatal exits (`ivn/asc_emergence_qc.py:1759-1788`)
`_find_aperture_faces` only stitches an incisal roof adjacent to a palatal side exit when every vertex lies within `1e-11 * max(1, |top|)` of the global coronal maximum. Any `0.01°` (`0.66 μm`) roof tilt drops the roof from `exit_opening` and turns a thick palatal exit into `0.0 mm FAIL`.
- **Repro (`0`, `1000`, `5000 mm`, `prof_yz=[(-3,0),(3.5,0),(3.5,3),(3.5,6-dz),(-0.3,6),(-3,3)]`, `platform=(0,0.456,0), piv=1.0, α=15°, R_bore=0.8`):** `dz=0` (`0°` flat) -> **`PASS 1.327388 mm`**; `dz=3.8*tan(0.01°)=0.000663 mm` -> **`FAIL 0.0 mm`**; `dz=3.8*tan(1.0°)` -> **`FAIL 0.0 mm`**.
- **Fix:** Replace the exact `top - 1e-11` flat-plane check with a continuous coronal-roof/exiting-surface criterion that tolerates tilted/curved roofs while still measuring all exposed outer edges per P0-1.

## Verified Closures, Gates & Verification Tier
- **Closed from R3 & controls (both runtimes, `SE(3) 0/1000/5000 mm`):**
  - Exact R3 `P0-1` perforation repros (`β=44°/46°, α=24°/25°, x_sh=0.95/0.98`) -> **`FAIL 0.0 mm`**; narrow flat-roof perforation (`A2 flat_narrow_perf`) -> **`FAIL 0.0 mm`**.
  - Exact R3 `P1-1` repros (anterior incisor -> **`FAIL 0.10 mm`**, `5.5°` sloped bevel -> **`FAIL 1.00 mm`**) and `15°` barrel-vault control -> **`PASS 2.50 mm`**.
  - R3 `P2-1` (`#134 V2-138 ReviewGraph` in `asc_emergence_step.py:42-193`) **FULLY CLOSED**: Py3.9.10 `list.__getattribute__`-safe; valid `None`/empty/populated (`edited_by_clinician` + reserved note)/`deepcopy` unmutated; MRO descriptor/`None`/int overrides on all 8 fields + `Artifact.state`, deleted/replaced `log`/`add`/`__deepcopy__`, `ReviewGraph`/`_AuditLogList` `__getattribute__` forges, `_AuditLogList` `_owner`/`__iter__`/`__len__` overrides, foreign log, extra/`K(str)` keys in `_log_entries.__dict__`, `K(str)` in `g.a`/`_chain_bindings`, `1e10/1e12` forges, and `phi_f06_guard` zero-echo (`x.a.m_850`, `R46Xam850`, `0x0010|0x0020` rejected zero-echo; `exam_123`, `Răng-11` accepted) all verified.
  - Negative controls (`0.4 mm` wall FAIL, `30°` angle FAIL) intact.
- **Git, suites & gates (`0` installs, `0` skips):** `0` edits in `tests/contracts/`, `ivn/phi_f06_guard.py`, `ivn/review.py`; clean `git diff --check main..a8597676`; clean `git merge-tree --write-tree main a8597676` (`6e143a8c`). `tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py` passed **`61/61`** on `.venv 3.14.6` (`-n 1`, `22.10s`) and **`61/61`** on headless `PythonSlicer 3.9.10` (`pytest 8.4.2`, `51.35s`); Py3.9 AST (`3/3`), `check_portability.py` (`0`), `check_windows_readiness.py` (`328` files, `0`), `check_wp_gate.py --wp V2-132 --base main` (`OK`).
- **Verification tier:** Synthetic geometry + independent adversarial probes + local headless macOS demo smoke only; NOT Slicer GUI, Windows workstation, or clinical validation.
