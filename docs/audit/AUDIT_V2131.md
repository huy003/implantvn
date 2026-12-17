VERDICT: PASS
Audited Commit SHA: `4d99ed0` (`team/AUDIT-V2131` / `V2-131`) · Main Base SHA: `db46219` (`merge-base: bcc5efe`) · Auditor: `Neon Extra` (opposite model to `Carbon High`)
Counts: `P0: 0 | P1: 0 | P2: 1 | P3: 2`

## Executive Verdict
- **P0 Lock Released (`#02 P0` CLOSED):** `V2-131` (`4d99ed0`) cleanly closes all 4 `XA-CORE-GEO3` (`GPT-6.3 Astra xhigh`) findings (`#02 P0`, `#15 P2`, `#19 P2` core, `#20 P2`) in `ivn/tooth_isolate.py` and `ivn/seg_post.py` with **0 P0** and **0 P1** findings across both runtimes.
- **Scope & Gates:** Exact 4 files vs `merge-base bcc5efe` (`ivn/tooth_isolate.py`, `ivn/seg_post.py`, `tests/test_v2_131_tooth_isolate_p0_pose_and_seg_post_astra_hotfix.py`, `outputs/agent_mailbox/to_claude/V2-131_DONE.md`), `0` edits in `tests/contracts/`, `0` legacy branding, Python `3.9` AST + `from __future__ import annotations` PASS, `check_portability.py` `0` violations, `check_windows_readiness.py ivn slicer scripts` `270 files, 0 findings`, clean `git merge-tree --write-tree main HEAD` (`0c3e327`).

## Dual-Runtime Independent Verification (via `resource_guard.py --kind python --wait`, no Slicer GUI)
- **`.venv` (`Python 3.14.6` / `NumPy 2.5.5`, `ivn.__file__` & `ImplantVNLib.__file__` inside `AUDIT-V2131`):**
  - `pytest -q -n 1 --tb=short -p no:cacheprovider -rs` (`test_v2_131`, `test_v2_22_tooth_isolate`, `test_seg_post`, `test_v2_11_cad_algorithms`): **`174 passed, 0 failed, 0 skipped in 12.52s`**.
  - Independent adversarial probe (`#02` 16-pose `SE(3) ±1000 mm` + dense razor-edge sweep + swapped target + 100:1/4:1 anisotropic shear, `#15` max/3-axis/neg shear + `1e155` rejection, `#20` generator/`memoryview`/`__array__`/`np.bool_`/nested `deque`): **PASS (0 silent pose flips)**.
  - Real CBCT (`IMPLANTVN_DEMO_BUNDLE_DIR=.../outputs/demo_bundles`): `real_lower` (`fdi=46`, `58,235` vox, `+1000 mm XOR=0`, `mesh_vol=465.631744`, `diff=1.14e-13`, `euler=2`, `si=0`, `marching_tets`, `hazard_lost=0`), `real_upper` (`fdi=24`, `11,247` vox, `+1000 mm XOR=0`, `mesh_vol=480.811769`, `diff=1.71e-13`, `euler=2`, `si=0`, `marching_tets`, `hazard_lost=0`).
- **Headless `PythonSlicer` (`3.9.10` / `NumPy 1.26.4`, inline `-c`, `ivn.__file__` & `ImplantVNLib.__file__` inside `AUDIT-V2131`):**
  - Identical adversarial probe PASS (`0` silent flips); `real_lower` (`58,235` vox, `+1000 mm XOR=0`, `mesh_vol=465.442667`, `diff=1.14e-13`, `flying_edges`, `euler=2`, `si=0`, `1.52s`), `real_upper` (`11,247` vox, `+1000 mm XOR=0`, `mesh_vol=480.366141`, `diff=5.68e-14`, `flying_edges`, `euler=2`, `si=0`, `0.61s`); `scripts/bench_v2_22_tooth_isolate.py --real` PASS on both cases (`pose_match=True`, `stencil_match=True`, `late_runner_blocked=True`).

## Non-Blocking Findings (`P2`: 1, `P3`: 2)
- **`P2-1` (`ivn/seg_post.py:747-771, 805-830`, `mask_qc_report` per-entry forged-`LabelExpectation` & custom-`Mapping` edge cases):**
  - Repro (both `3.14.6` & `3.9.10`): (a) Passing a forged 0-criterion `LabelExpectation` (`object.__new__`) for `"canal"` alongside a valid expectation for `"bone"` bypasses the global `checks_run == 0` guard (`evaluated=True, passed=True, unchecked_labels=(), warnings=()` despite 0 checks on `"canal"`); (b) forged `may_touch_fov="false"` passes on an FOV-touching mask (`touches=('k_min','j_min','i_min')`, `passed=True`); (c) a custom `Mapping` yielding duplicate `"canal"` keys `(failing_exp, forged0)` silently overwrites the failure in `dict(exp_items)` (`passed=True`); (d) a draining `masks` `Mapping` with `len=1, items=()` raises raw `IndexError` at line 754 instead of `SegPostError`.
  - **Recommended follow-up:** Re-validate each `LabelExpectation` via `LabelExpectation.__post_init__` (and exact `type(v) is LabelExpectation`), materialize `masks.items()` before checking emptiness, and reject duplicate keys in `masks`/`expectations`.
- **`P3-1` (`ivn/tooth_isolate.py:162-164`):** Private helper `_partition(..., metric=diag(1,-1,1))` checks `max(diag(g)) > 0` without checking PSD (unreachable from public `isolate_tooth`, which always passes `A.T @ A`).
- **`P3-2` (`ivn/tooth_isolate.py:339-340`, pre-existing outside V2-131 diff):** `_surface` flips subdivision at exact `sx = 1.01 + 1e-12` across `SE(3)` poses (`n_verts in {998,5414}` `.venv` / `{270,1400}` `PythonSlicer`, `vol_span=4.72/7.35 mm³`), though selected mask voxels remain `XOR=0`.
