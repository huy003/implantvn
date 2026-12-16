VERDICT: FAIL

# AUDIT-V288 — Independent Adversarial Cross-Model Audit of `V2-88 @ 3566fa1` (Neon Extra)

**Findings: `2 P0 · 3 P1 · 2 P2 · 1 P3`.** Audited in `AUDIT-V288` (`team/AUDIT-V288`); 0 source/test edits, no Slicer GUI, no merge/push; all Python/`pytest`/`PythonSlicer` runs wrapped in `resource_guard.py --kind python --wait`.

## 1. Scope, Imports, Pytest, Real Cases & Static Gates (PASS)
- **Diff & Merge:** `git diff 9db8ba1..3566fa1 --stat` = exact 5 allowed files (`ivn/crown_eval.py`, `ivn/crown_axis.py`, `slicer/ImplantVN/ImplantVNLib/logic/prosthetic_step.py`, `tests/test_v2_88_crown_contact_map_and_screw_channel_qc.py`, `outputs/agent_mailbox/to_claude/V2-88_DONE.md`; `+2507/-1`); `0` `tests/contracts/` edits; `0 legacy ortho branding`; `git merge-tree --write-tree main HEAD` clean (`abe87724`).
- **Imports:** `ivn.__file__` & `ImplantVNLib.__file__` resolve strictly inside `AUDIT-V288` on `.venv` (`3.14.6`) & `PythonSlicer` (`3.9.10`).
- **Pytest & Gates:** `pytest -q -n 1 --tb=short test_v2_88* test_v2_72* test_crown_eval.py` -> `118 passed` (`41.84s`); `AST_39_OK 4 3.9.10`; `check_portability.py` (`0` violations); `check_windows_readiness.py ivn slicer scripts` (`267` files, `0` findings); `check_wp_gate.py --wp V2-88 --base main` (`OK`).
- **PythonSlicer 3.9.10 Real Cases:** `real_lower` (`49,742`-face patch, `min_occ=-0.7176 mm`, `occ_area=5.254 mm2`, `pen_area=9.416 mm2`, `17.54s`) & `real_upper` (`102,655`-face patch, `min_occ=3.8052 mm`, `8.05s`): `ESTIMATED`/`draft_ai`, `requires_doctor_confirmation=True`, `allow_nan=False` JSON, `ReviewGraph` immutable.
- **Contact-Map Checks Passed:** Exact point-to-triangle (`0.100000 mm` on 500 mm plane), exact straddling penetration/band areas (`8.000/4.000 mm2`), closed concave cup (`+0.5/-0.5 mm`), open saddle (`+0.198/-0.198 mm`), inward closed antagonist rejected, `SE(3)` `1000 mm` drift `3.55e-13`, `EvilStr`/`EvilFloat` clean.

## 2. Blocking Findings (`P0` & `P1`) — Exact Repros
- **P0-1 (`ivn/crown_axis.py:566-591,700-754`) — Silent `PASS` / missed lateral wall perforation on tilted channels:** `_has_axis_cavity` probes `0.5*(max(0,s_min_lat)+uniq_t[0])`, hitting empty air (`wn=0`) below any subcrestal solid crown (and line `713` sets `has_cavity=True` on open single-shell crowns); then `radial_sign>0` drops perforated outer faces (`radial_sign<0`) from `outer_lat_ids` into `inner_lat_ids`.
  - *Repro (3.14 & 3.9.10):* Solid box `[-5,5]^2 x [4,12]` (or bottomless open box), `platform=(0,0,0)`, `u_imp=(0,sin 38°,cos 38°)`, `u_occ=(0,0,1)`, `r_ch=1.2`, `max_ang=45`, `req_wall=1.0`, `buccal=(1,0,0)` -> ray punctures `+y` wall at `(0,5.0,6.4)` (true `outer_clr=0`), yet returns `outer_clr=5.0000`, `min_wall=3.3333`, `lateral_wall_perforation=False`, **`status="PASS"`**. Same bug hits `generate_virtual_crown(46,(0,0,8),(0,0,-1),8,8,8)` at `40°` (`exit=(0,3.631,4.327)`, `outer_clr=3.6000`, `lat_perf=False`) and hollow box `o=5,i=1.5,z=[4,12]` at `42°` (`outer_clr=1.5618`, `lat_perf=False`).
- **P0-2 (`ivn/crown_axis.py:690-697`) — `|n·u_occ|<cos(45°)` ignores `>=45°` sloped cervical emergence / beveled walls:**
  - *Repro:* Closed crown with cervical neck `r=1.4 mm` (`z=0`) flaring to `r=5.0 mm` (`z=2.5`, `55°` slope, `|n·z|=0.821`) and `r_ch=1.5 mm` (360° neck perforation, true wall `-0.10 mm`) -> returns `outer_clr=4.9893`, `min_wall=3.4893`, `lateral_wall_perforation=False`, **`status="PASS"`**.
- **P1-1 (`slicer/.../prosthetic_step.py:762-886`) — Readout accepts forged/contradictory structs as `"PASS"`:** Zero cross-field checks.
  - *Repro (3.14 & 3.9.10):* `replace(cm, status="PASS", occlusal_status="FAIL")` or `min_occlusal_clearance_mm=-5.0, pen_area=25.0` or negative `unsigned_distances` (`-2.0`) -> `"status":"PASS"`. `replace(ch, status="PASS", lateral_wall_perforation=True, angulation_ok=False, wall_thickness_ok=False, emergence_zone="facial_incisal_risk", angulation_deg=85>20, min_wall=-2<1)` -> **`"status":"PASS"`**.
- **P1-2 (`ivn/crown_axis.py:486-545`) — `_clip_triangles_forward_halfspace` `eps=-1e-12` extrapolation explosion:** Classifies `h>=-1e-12` as inside but clips against `h=0` unclamped (`ha/(ha-hb)=-500,000` for `ha=-0.999999e-12, hb=-1.000001e-12`, flinging vertex `500 km`).
  - *Repro:* Closed grooved crown (true `outer_clr=4.0000`, `min_wall=2.8000`, `PASS`) with `2e-18 mm` bottom-vertex roundoff around `-1e-12` -> `outer_clr=1.7889`, `min_wall=0.5889`, false **`status="FAIL"`**.
- **P1-3 (`ivn/crown_axis.py:759-785`) — `180°` opposite-axis cervical exit & `90°` mesial perforation misclassified:**
  - *Repro:* Box `[-5,5]^2 x [0,10]`, `platform=(0,0,5)`, `u_imp=(0,0,-1)` (`180°`), `max_ang=180`, `buccal=(1,0,0)` -> exits bottom `(0,0,0)` yet returns `emergence_zone="occlusal_cingulum"`, **`status="PASS"`** (`buccal=None` -> `UNKNOWN`, **`PASS`**). At `90°` mesial perforation (`u_imp=(0,1,0)`, `buccal=(1,0,0)`): `emergence_zone="occlusal_cingulum"` despite `lat_perf=True`.

## 3. Non-Blocking (`P2` / `P3`) & Verification Limits
- **P2-1 (`crown_eval.py:110`, `crown_axis.py:354`, `prosthetic_step.py:696`):** `10**400` raises raw `TypeError` (`np.isfinite`) or `OverflowError` (`float(...)`) instead of `CrownEvalError`/`CrownAxisError`/`ProstheticStepError`.
- **P2-2 (`crown_eval.py:682,973-977`):** (a) Inverted closed `CrownTiBaseResult` (`volume=-8`) skipped by `not is_tibase` and accepted as antagonist; (b) unreferenced crown vertex passes `check_mesh` and corrupts `min_occlusal_clearance_mm` (`-0.5` vs true `+0.5`).
- **P3-1 (`crown_eval.py:888-902`):** Open-rim concave dome projects exterior crown vertices onto inward rim normal (negative sign); coarse crown interior penetration invisible to vertex-only sampling (documented by `test_32`).
- **Limits:** Verified on macOS ARM64 (synthetic + headless `PythonSlicer 3.9.10` `real_lower`/`real_upper`); live Slicer GUI, Windows workstation, and clinical validation not run. **VERDICT: FAIL — fix P0-1..P0-2 & P1-1..P1-3 before merge.**
