VERDICT: FAIL
Audited Commit SHA: 2359f42f
P0: 1 | P1: 1 | P2: 1 | P3: 0

# AUDIT-V2132R3 — V2-132 R4 Cross-Ecosystem Delta Sign-Off (Carbon High)

Hold sign-off on `team/V2-132` @ `2359f42f928c882a2685b31c8aecc8a0248435a9` (`main` @ `f0720d27`, clean merge-tree `c3afb548`). All exact `AUDIT_V2132R2` repros and `30/30` tests pass on both `.venv 3.14.6` and headless `PythonSlicer 3.9.10`, but three residual defects remain reproducible identically on both runtimes across origin and `SE(3) 1000–5000 mm`.

## Open Findings (Both Runtimes: `.venv 3.14.6` & `PythonSlicer 3.9.10`)

### P0-1 — Oblique-bore far-lip perforation across `> 45°` walls bypassed (`ivn/asc_emergence_qc.py:1923-1929`)
The R4 shoulder-crease check explicitly skips neighbors steeper than `45°` (`face_normals_bore[nb] @ exit_nrm_bore < _COS_APERTURE_TURN`), while the slab loop clips at `s <= s_out`. When an oblique clinical bore (`24°–25°`) exits near a sharp shoulder (`r_sh < R_bore`), the bore cylinder pierces the steeper wall above `s_out` (`0.0 mm` true wall), yet by `s = s_out` the wall has flared outward past `R_bore + min_wall`, flipping `0.0 mm FAIL` -> **`PASS`**.
- **Repro (`0`, `1000`, `5000 mm`):** Extrude `prof_xz = [(-5,0),(4,0),(4,z_knee),(x_sh,6.0),(-5,6.0)]` (`half_y=4.0`, `z_knee=6-(4-x_sh)*tan(β)`), `piv_z=1.0, piv_x=-5*tan(α), R_bore=1.0, min_wall=0.8`: `β=44°, α=24°, x_sh=0.95` (`r_sh=0.868`) -> **`FAIL 0.0 mm`**; `β=46°, α=24°, x_sh=0.95` (pierces at `z=5.897, s=s_out+0.333`) -> **`PASS 0.824241 mm`**; `β=46°, α=25°, x_sh=0.98` (`r_sh=0.888`, pierces at `z=5.914`) -> **`PASS 0.967121 mm`**.
- **Fix:** Remove the `< _COS_APERTURE_TURN` skip in `L1925` so every non-seam boundary edge of `exit_opening` entering `{r <= R_bore}` above `s_in` fails as `0.0 mm`.

### P1-1 — Incisal crest walk runs down labial/cervical walls (`ivn/asc_emergence_qc.py:2093-2099`)
`limit = abs(inclinations[crest-1]) if crest else pi/2` followed by `limit = 3.0 * inclinations[crest]` inherits steep palatal slopes (or `90°` when `crest == 0`) and amplifies any `>= 30°` step past `90°`, walking straight down the labial wall to the cervical base and flipping `FACIAL_ESTHETIC_EXIT_VIOLATION` (`FAIL`) -> **`PASS`**.
- **Repro (`0`, `1000`, `5000 mm`, `min_facial_margin=2.0, max_exit_facial_cos=0.1`):**
  - **Anterior incisor:** `prof_yz = [(-3.0,0),(2.2,0),(2.2,3.0),(1.5,7.0),(0.0,9.0),(-3.0,3.0)]` (`half_x=3.5`), `platform=(0,-0.6,0), piv=1.0, R_bore=0.5, is_esthetic=True`: true margin to incisal edge `(0.0, 9.0)` is `0.10 mm FAIL`, yet selects cervical `(2.2, 3.0)` -> **`PASS 2.300000 mm`** (`cos=-0.8944`).
  - **Sloped bevel (`5.5°` roof):** `prof_yz = [(-3.5,0),(3.5,0),(3.5,4.0),(0.0,5.0),(-3.5,5.34)]` (`half_x=3.5`), `platform=(0,-1.6,0), piv=0.5, R_bore=0.6, is_esthetic=True`: true margin to `(0.0, 5.0)` is `1.00 mm FAIL`, yet selects collar `(3.5, 4.0)` -> **`PASS 4.500000 mm`** (`cos=0.0967`).
- **Fix:** Cap facial crest continuation by an absolute incisal/occlusal tangent bound instead of propagating steep palatal slopes or tripling downhill angles across facial cliffs.

### P2-1 — `#134 V2-138 ReviewGraph` class-layout & `__getattribute__` bypasses (`asc_emergence_step.py:42-79`)
`_validate_review_graph` uses `vars(...)` and checks only `ReviewGraph.log`, leaving it weaker than `main`'s `guide_export_package_step.py:98-145`. Both runtimes still return **`PASS`** for: (1) MRO descriptor injection on all `8/8` `ReviewGraph` fields (`a`, `_events`, `_log_entries`, `_artifact_specs`, `_chain_bindings`, `_retired_decision_seals`, `_version_bump_ns`, `_graph_nonce`); (2) `_AuditLogList._owner` property, `__iter__`, `__len__` overrides and extra keys in `vars(log)`; (3) `_AuditLogList.__getattribute__` forging a **foreign log** past `_owner is not graph` and `ReviewGraph.__getattribute__` forging a raw `object.__new__(ReviewGraph)`; (4) `K(str)` keys in `g._chain_bindings`.
- **Fix:** Pin `cls.__mro__` and raw class dict entries (`fields | {"__dict__", "__getattribute__"}` on `ReviewGraph`; `{"_owner", "__dict__", "__getattribute__", "__iter__", "__len__"}` on `_AuditLogList`), read storage via `object.__getattribute__(obj, "__dict__")`, require exact `{"_owner"}` keys on `_log_entries`, and reject non-`str` keys in `_chain_bindings`.

## Verified Closures, Gates & Verification Tier
- **Closed from R2 & controls:** Prior `P0-1` (`frustum48 dz=0/1e-5/1e-3`, `perim6 0.01°/1°/5°` -> `0.0 FAIL`; barrel vault `15/16` + adaptive `1:3`/`1:2.3`/`5pt` -> `2.50 PASS`), prior `P1-2` (`prof_bevel eps=0..0.01`, `tilt=1e-6°` -> `1.00 FAIL`), `P2-2` (`1e10/1e12` forges rejected in core & step), negative controls (`0.4 mm` wall, `30°` angle FAIL), valid/empty/populated/deepcopy/`None` `ReviewGraph` unmutated, `K(str)` in `g.a`/`vars(g)` rejected unmutated, legacy `{a, log}`/deleted-replaced `log`/subclass/foreign-log baseline rejected, and `ivn/phi_f06_guard.py` zero-echo (`x.a.m_850`, `R46Xam850`, `0x0010|0x0020` rejected zero-echo; `exam_123`, `Răng-11` accepted).
- **Git, suites & gates (worktree `ivn`, `0` skips, `0` installs):** `HEAD == team/V2-132 == 2359f42f`; `0` edits in `tests/contracts/`; clean `git diff --check`; clean `git merge-tree --write-tree main HEAD` (`c3afb548`, `0` diff on `ivn/review.py`/`ivn/phi_f06_guard.py`). `tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py` passed `30/30` on `.venv 3.14.6` (`-n 1`, `21.57s`) and `30/30` on headless `PythonSlicer 3.9.10` (cached `pytest 8.4.2`, `52.52s`), including `real_lower`/`real_upper` smoke; Py3.9 AST (`3/3`), `check_portability.py` (`0`), `check_windows_readiness.py` (`316` files, `0`), `check_wp_gate.py --wp V2-132 --base main` (`OK`).
- **Verification tier:** Synthetic geometry + adversarial probes + local headless macOS `real_lower`/`real_upper` smoke only; NOT Slicer GUI, Windows workstation, or clinical validation.
