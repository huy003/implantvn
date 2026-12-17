VERDICT: PASS
# AUDIT-V290R4 — Wave 13 Finale Independent Re-Audit of `V2-90 R5` (`c0b36b5`) · Neon Extra
Audited commit SHA: `c0b36b5` · Main base SHA: `bcc5efe` (live `main @ db46219`, `git merge-tree` clean `ffaa2961fc`, `0` conflicts).
Counts: **0 P0 · 0 P1 · 1 P2 · 0 P3** (ALL `AUDIT-V290R3` blocking findings `P1-1R3(a)/(b)/(c)` & `P1-2R3` **100% closed** on BOTH `.venv 3.14.6` & `PythonSlicer 3.9.10`; 1 non-blocking P2 corner noted).
Branch `team/AUDIT-V290 @ c0b36b5`; 0 edits to `ivn/`, `slicer/`, `tests/`, `scripts/`, `outputs/`; no Slicer GUI; no merge/push; all Python wrapped via `resource_guard.py`.
Verification level: synthetic adversarial probes + headless `.venv 3.14.6` & `PythonSlicer 3.9.10` on VTK saddle arch & `real_lower`/`real_upper` (no live GUI, Windows, or clinical validation).

## 1. Scope, Imports, Static Gates, Pytest, VTK Saddle Arch & Real Cases (All Pass)
- **Scope & Branding:** `git diff --name-only main...c0b36b5` touches ONLY the 5 allowed `V2-90` files (`ivn/print_model.py`, `ivn/tooth_isolate.py`, `slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py`, `tests/test_v2_90_model_builder_articulator_and_print_qc.py`, `outputs/agent_mailbox/to_claude/V2-90_DONE.md`) + `docs/audit/AUDIT_V290*.md`; `0` edits in `tests/contracts/`; `0 legacy ortho branding` (`5/5` clean).
- **Imports & 4 Static Gates:** `ivn.__file__` & `ImplantVNLib.__file__` resolve strictly inside `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V290` on both `.venv 3.14.6` & `PythonSlicer 3.9.10`. `AST_39_OK 4 3.9.10` · `check_portability.py` (`0` violations) · `check_windows_readiness.py ivn slicer scripts` (`267 files, 0 findings`) · `check_wp_gate.py --repo "$PWD" --wp V2-90 --base main` (`OK`).
- **Pytest (`.venv 3.14.6`):** `pytest -q -n 1 --tb=short tests/test_v2_90_model_builder_articulator_and_print_qc.py tests/test_v2_46*.py` → **`182 passed, 0 failed in 45.71s`**.
- **VTK Saddle Arch & Real Cases (`PythonSlicer 3.9.10`, `ReviewGraph` immutable):** VTK saddle arch (`15372` faces): `hm_w=1.9908`, `qc_w=1.9767`, `plan=0.2500`, `drains=1`, `PASS/PASS`, `se3_w=2.09e-14`, `se3_p=2.88e-14` (`t_hm=1.23s`, `t_qc=16.42s`). `real_lower` (`PASS`, `5.43s`) & `real_upper` (`PASS`, `1.63s`).

## 2. Independent Verification of Both Final `AUDIT-V290R3` Fixes (Dual-Runtime `.venv 3.14.6` & `PythonSlicer 3.9.10`)
- **P1-1R3(a) Floating interior-cavity bypass — CLOSED:** `40×30×20` hollow box (`wall=2.0`) with `0.1 mm` or `0.01 mm` pinhole & `3.0→0.1 mm` funnel at `z=3.55/3.5/0.0` (center & off-center `(10,10,6.0)`, `axis_lps=None`/`(1,0,0)`/`(0,0,1)`/oblique) → **`valid_drains=0, FAIL`** across `7/7` (`id + 6/6 SE(3) 1000 mm`) on both runtimes.
- **P1-1R3(b) Thick-plinth `s_hi` bypass — CLOSED:** `40×30×30` box (`wall=2.0`, `20 mm` plinth, bore `r=3.0` → `0.1 mm` pinch at `z=[17.5,20.0]`), `DrainHoleSpec("DRN_1", (20,15,0.0), 3.0)` (`min_drain=1.5` & `3.0`) → **`valid_drains=0, FAIL`** across `7/7` (`id + 6/6 SE(3) 1000 mm`) on both runtimes.
- **P1-1R3(c) Curved U-arch lingual drain — CLOSED:** Valid `4×4 mm` (`r=2.0`) lingual drain passing `1.0 mm` from anterior palatal arch curve `8–12 mm` away (`axis=(-1,0,0)` & `None`) → **`valid_drains=1, PASS`** across `7/7` (`id + 6/6 SE(3) 1000 mm`) on both runtimes.
- **P1-2R3 Recessed hollow base with inward skirt lip — CLOSED:** `40×30×24` hollow box (`wall=2.0`, `4.0 mm` recessed central base `z=4`) with one-edge lip (`x=3..6, z=0..2`), `60%` lip, AND `87%` `360°`-frame lip → **`plan_err=4.0000 mm, base_planarity_ok=False, FAIL`** across `7/7 SE(3)` on both runtimes; flat-base `z=8` side-drain control stays **`0.0000 mm, PASS`** (`3/3 id+SE(3)`).

## 3. Non-Blocking Observation (1 P2)
- **P2-1R4 (`ivn/print_model.py:2959-2995`):** On a `20 mm` plinth bore entering a side-wall-adjacent or narrow chamber whose local radial clearance is strictly `< min_drain_r` (`1.40 < 1.50 mm`), a mid-range `0.80 mm` pinch (`[0.5*r, r)` with `r_cav/r_pinch <= 2.0`) slips past `pinch_reexpand` and can flip `FAIL` (id) → `PASS` (`2/2 SE(3)`) on `k/16` step alignment (all normal interior cavities `r_cav >= min_drain_r` & `<0.5*r` pinches fail closed). Follow-up: widen `pinch_reexpand` (`rv < min_drain_r - 1e-6`, `running_top_max > rv + 0.1`) & use vertex-anchored `s_top_cands`.

## 4. Verdict
**`VERDICT: PASS`** (`0 P0 · 0 P1 · 1 P2 · 0 P3`). `V2-90 R5` (`c0b36b5`, base `bcc5efe`) is cleared for Wave 13 merge.
