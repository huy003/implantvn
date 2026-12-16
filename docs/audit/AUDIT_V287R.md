VERDICT: PASS

# AUDIT-V287R — Surgical Cross-Model Re-Audit of `V2-87 R2` (`875f861`) · Gemini 4 Neon Extra

**Counts: `0 P0 · 0 P1 · 0 P2 · 3 P3` (non-blocking).** Branch `team/AUDIT-V287` (`875f861`); `0` edits to source/tests, no Slicer GUI, no merge/push; all Python/`pytest`/`PythonSlicer` runs wrapped via `resource_guard.py --kind python --wait`.

## 1. Scope, Imports, Pytest, Real Cases & 4 Static Gates
- **Scope & Merge:** `git diff 9db8ba1..875f861` touches exact 5 V2-87 files (`ivn/catalog_select.py`, `ivn/bone_audit.py`, `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py`, `tests/test_v2_87_parametric_implant_mesh_and_cortical_audit.py`, `outputs/agent_mailbox/to_claude/V2-87_DONE.md`) + `docs/audit/AUDIT_V287.md`; `0` edits in `tests/contracts/`; `0 legacy ortho branding`; `git merge-tree --write-tree main HEAD` clean (`9428599dbc`, `0` conflicts).
- **Strict Worktree Imports:** `ivn.__file__` & `ImplantVNLib.__file__` resolve strictly inside `.../implantvn-team-wt/AUDIT-V287` on BOTH `.venv` (`3.14.6`) and `PythonSlicer` (`3.9.10`).
- **Pytest (`-q -n 1 --tb=short`):** Targeted suite (`test_v2_87*`, `test_bone_audit*`, `test_catalog*`, `test_implant_edit.py`) = **`260 passed, 0 failed`** (`10.24s`); extended (+ `test_v2_28`, `test_k24`, `test_a1133`) = **`307 passed, 0 failed`** (`11.37s`).
- **Headless `PythonSlicer 3.9.10` Real Cases:** PASS on BOTH `real_lower` (`[450,550,550]`, `mandible`) & `real_upper` (`[262,394,394]`, `maxilla_skull`): `Euler=2`, `vol=100.493 mm3`, `mask_certified=False -> UNKNOWN`, `SE(3) 1000 mm diff=0.00e+00`, `allow_nan=False`, `0` PHI/paths, `ReviewGraph` immutable.
- **4 Static Gates:** `AST_39_OK 4 3.9.10` · `check_portability.py` (`0 violations`) · `check_windows_readiness.py ivn slicer scripts` (`267 files, 0 findings`) · `check_wp_gate.py --repo "$PWD" --wp V2-87 --base main` -> **`OK`**.

## 2. Surgical Verification of All `AUDIT_V287.md` Closures (`.venv 3.14.6` & `PythonSlicer 3.9.10`)
- **P1-1 (`implant_edit.py`, `implant_bone_envelope_summary`) — CLOSED:** **38/38** forged/contradictory payloads rejected with `PlacementEditError` (**0 forged `"PASS"`**): sector full/partial FOV truncation vs top-level `fov_truncated=False`, `vc+tc!=rc`, sector/all-sector/top-level dehiscence & below-threshold wall vs `PASS`, non-empty/duplicate/list/`tuple`-subclass `unknown_reasons`, `min_wall>max_probe`, truncated/empty carrying non-`None` wall, `FAIL` with `min_wall=None` or passing wall, `sat+trunc>total`, `deh+fen!=df`, subclassing `PeriImplantBoneEnvelope`/`PeriImplantSectorAudit`, and `object.__setattr__` mutations (`UNKNOWN->PASS`, `FAIL->PASS`, sector dehiscence, `requires_doctor_confirmation=False`, `review_status="approved"`, `EvilStr("PASS")`).
- **P2-1 (`catalog_select.py`, `bone_audit.py`) — CLOSED:** `UserList`, `deque`, `np.bool_`, generators, nested/infinite generators, `ndarray(dtype=object)`, and `__array__` bool wrappers mixing `True`/`0.0` are 100% blocked on `pose_lps`, `implant_pose_lps`, and `bone_affine`; clean float generators pass.
- **P2-2 (`catalog_select.py`, `bone_audit.py`) — CLOSED:** `n_angles=10**400`/`721`, `n_depths=10**400`/`257`, `n_segments=10**400`/`513`, and huge `max_probe_mm/step_mm` (`100/1e-3`, `1e300/1e-300`, `10000.001/1`, `10**400/1`, `6/1e-12`) all fail closed in `<0.2 ms` (`CatalogSelectError`/`BoneAuditError`).
- **P2-3 (`catalog_select.py`) — CLOSED:** Exact repro (`length=1, collar=1-2**-53, dome=0.4*2**-53, d=4, da=0.2`) & sub-ULP domes fail closed at `ParametricImplantSpec`; near-ULP domes (`2**-52`, `4*2**-52`) & `collar=1e-300` fail closed in `build_parametric_implant_mesh` (0 negative radius/flat dome rings).
- **P3-1 & P3-2 — CLOSED:** `min_wall_thickness_mm=1e-10` with `wall=5e-10` returns `PASS` with `deh=fen=below=0.0` (`wall=5e-11 -> FAIL` with `deh>0`; likewise `1e-15`); `ParametricImplantSpec(1e150, 1e150, 1e150)` fails closed with `CatalogSelectError`.

## 3. Non-Blocking Residual Advisories (`3 P3`)
- **P3-1 (`ivn/bone_audit.py:491,555`):** `n_full=floor(max_probe/step+1e-9)` lets `s_list[-1]` overshoot `max_probe` by up to `1e-9*step` when `step>1` (e.g. `max_probe=200-5e-8, step=100 -> wall=max_probe+4e-8`), which `implant_bone_envelope_summary` rejects; clamp `min(k*step, max_probe)`.
- **P3-2 (`ivn/catalog_select.py:343`, `ivn/bone_audit.py:310`):** `_sanitize_matrix_input*` fall-through `return obj` accepts custom `__len__`+`__getitem__` (no `__iter__`) bool sequences, and 2D `memoryview(bool)` raises raw `NotImplementedError` instead of module error.
- **P3-3 (`ivn/catalog_select.py:727`, `implant_edit.py:2079`):** `build_parametric_implant_mesh` omits `isfinite(topo.surface_area)` (`1e100 mm` returns `surface_area_mm2=inf`); `implant_bone_envelope_summary` omits `s_df!=0.0` in line 2079 (forged `s_df=9e-10` within `1e-9` tol passes) and accepts forged `FAIL` with `min_wall>=thresh` + `deh=0.5`.

Verification level: **synthetic adversarial probes + headless `PythonSlicer 3.9.10` on `real_lower`/`real_upper`** (macOS ARM64; no Slicer GUI, no Windows workstation, no clinical validation). **VERDICT: PASS — `V2-87 R2` (`875f861`) approved for merge to `main`.**
