VERDICT: FAIL

# Independent Adversarial Re-Audit — `AUDIT-V2111R` (`Carbon High`)
- **Audited SHA:** `a852249` | **Main SHA:** `bcc5efe` (branch `team/AUDIT-V2111`, merge-base `b0cceab`) | **Counts:** `P0: 0 | P1: 1 | P2: 0 | P3: 0`
- **Scope & Gates (ALL PASS):** Exact 4 NEW files (`ivn/socket_engagement_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/socket_engagement_step.py`, `tests/test_v2_111_immediate_socket_engagement_qc.py`, `outputs/agent_mailbox/to_claude/V2-111_DONE.md`) + `docs/audit/AUDIT_V2111.md`, `0` edits to existing/`tests/contracts/`, `0 legacy ortho branding`, clean `git merge-tree --write-tree main HEAD`, `AST_39_OK 3`, `check_portability` (`0`), `check_windows_readiness` (`0`/269), `check_wp_gate --wp V2-111 --base main` (`OK`).
- **Dual-Runtime Baseline (`.venv 3.14.6` & `PythonSlicer 3.9.10`, strict in-worktree imports):** `pytest -q -n 1 --tb=short -rs tests/test_v2_111_immediate_socket_engagement_qc.py tests/test_bone_audit.py` -> **`41 passed, 0 failed, 0 skipped`** (`10.56s`); `real_lower` & `real_upper` `UNKNOWN` uncert -> `PASS` cert (`ReviewGraph` 100% immutable).

## Closed `AUDIT-V2111` Findings (`5/6` Fully Closed)
- **`P1-1` CLOSED:** Sub-voxel `-0.010 mm`, grid `+0.10 mm`, `0.45`/`0.49`-voxel slivers, leading air slivers (`0.50 mm` & `0.10 mm`), and oblique `23°` `-0.015 mm` shift ALL preserve `gap~3.2–3.6 mm`, `apical=4.0000`, `graft=True`, `status=FAIL`.
- **`P1-2` CLOSED:** `0/6` `SE(3) 1000 mm` exact-boundary flips on oblique anisotropic `(0.15,0.25,0.50)` AND `0/6` on irrational `3/cos30°-2`; `1e-4` sub-limit violations still `FAIL`.
- **`P1-3` CLOSED:** `0.25x5 mm` 1-voxel labial dehiscence at `n_angles=36` (`0.0194 mm FAIL`), `2.0x6.0 mm` at `n_angles=8` (`0.0623 mm FAIL`), and 1-voxel z-hole `[11.9,12.0)` on `L=30, sz=0.10` (`0.0000 mm FAIL`) ALL caught.
- **`P2-1` CLOSED:** Overlapping `(bone, void)` and disjoint `(bone & ~void, void)` agree bit-for-bit (`apex_fenestration_detected=True` & all fields equal).
- **`P2-2` CLOSED:** Class `@property` on `ImmediateSocketEngagementQC.site_id`/`SocketImplantSpec.site_id`/`SocketEngagementThresholds.min_apical_engagement_mm` AND monkeypatching `Spec.validate`/`Thresholds.validate` ALL rejected.

## Remaining Blocking Finding (`P1`)
1. **`[P1-1R]` `ivn/socket_engagement_qc.py:222-236,349-355` & `socket_engagement_step.py:219-233,293-299` — F06 middle-dot/bullet unit spoofs & Vietnamese CBCT gray-value phrases bypass BOTH guards (`P1-4` residual):**
   - **Dual-runtime repro (`3.14.6` & `3.9.10`):** While all `36/36` prior `AUDIT-V2111` bypasses are blocked (`0` echo, `__cause__ is None`) and all `19/19` clean labels PASS, **`6` live F06 payloads** pass BOTH `validate_clean_label` and `_ui_validate_label`: **`"850 H\u00b7U"`** (`850 H·U`), **`"Độ xám: 850"`**, **`"H\u2022U"`**, **`"G\u00b7V_850"`**, **`"D\u00b72"`**, **`"Giá trị xám 850"`**.
   - **Fix:** Normalize interpunct/bullet separators (`\u00b7`, `\u2022`, `\u2219`, `\u2027`, `\u30fb`, `\uff65`) to `.` before F06/PHI scanning and add Vietnamese CBCT gray-value patterns `do[\s_.\-]*xam` / `gia[\s_.\-]*tri[\s_.\-]*xam` (`doxam` / `giatrixam`) to `_F06_UNIT_RE`/`_F06_STRIPPED_RE` in BOTH `ivn/socket_engagement_qc.py` and `slicer/ImplantVN/ImplantVNLib/logic/socket_engagement_step.py` (keeping all `19/19` clean labels passing and `0` echo).
