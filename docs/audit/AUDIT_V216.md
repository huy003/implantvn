# AUDIT_V216 — Independent Cross-Audit of WP V2-16

- **Target branch / commit**: `team/V2-16` (`1251797`)
- **Audit branch / worktree**: `team/AUDIT-V216` (`/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V216`)
- **Auditor**: Antigravity (Gemini)
- **VERDICT: PASS**
- **Findings summary**: `P0: 0`, `P1: 0`, `P2: 3` (non-blocking design/traceability notes)

## 1. Scope & Diff Inspected

Checked `git diff eaa8bfb..1251797` (7 files changed, 913 insertions):
- `ivn/real_setup.py` (337 lines)
- `scripts/ivn_setup_clinic.py` (52 lines)
- `slicer/ImplantVN/ImplantVNLib/logic/real_unlock_editor.py` (88 lines)
- `slicer/ImplantVN/ImplantVNLib/ui/real_setup_dialog.py` (126 lines)
- `slicer/ImplantVN/ImplantVNLib/ui/session_panel.py` (+14 lines)
- `tests/test_v2_16_real_setup.py` (282 lines)
- `outputs/agent_mailbox/to_claude/V2-16_DONE.md` (14 lines)

No product files (`ivn/`, `slicer/`, `config/`), `scripts/check_wp_gate.py`, or `scripts/check_portability.py` were modified by the audit.

## 2. Independent Counterexample Probes (`tests/test_audit_v216.py`)

Wrote `tests/test_audit_v216.py` probing:
1. **Real catalog validation (`ivn.real_setup.validate_catalog` / `check_pair` / `install`)**:
   - Blocks `SYNTHETIC` (case-insensitive) anywhere in catalog strings/lists/components/handpiece and `not_real_clinical_products` unless literal `False`.
   - Blocks `bool` (`True`/`False`), `NaN`/`Inf`/`-Inf`/`10**400`, and `<= 0` dimensions across implant `items`, `sleeve`, `pin`, `drill_kit`, and `handpiece` (`offset_mm < 0` and `handle_length_mm < 0` also rejected).
   - Blocks sleeve `OD <= ID` and `lip.diameter_mm <= OD`.
   - Blocks missing, empty, or whitespace-padded `manufacturer`, `system`, `source_note`, `catalog_version`, and item-level `manufacturer`/`system` mismatches.
   - Blocks `drill_kit` mismatches: incomplete/duplicate/sleeve-or-pin refs in `compatible_implant_refs`, `handpiece.kit_ref != drill_kit.kit_ref`, empty `available_drill_lengths_mm`, duplicate sleeve/pin refs (including `drill_sleeve`/`sleeve` and `model_pin`/`pin` alias collisions), and `T24` (`safety.drill_tip_length_mm`) mismatch with `drill_kit.drill_tip_length_mm`.
2. **29-threshold unlock validation & atomic save (`unlock_checks`, `validate_unlock`, `save_unlock`, `RealUnlockEditor`, `real_unlock`)**:
   - Verified 1-to-1 domain parity across all 29 `real_unlock.KNOWN_KEYS` vs `real_unlock._check_value`: `T12`/`T13` (`'any'`) accept negative/`0`/`>0`; 4 `'ratio'` keys accept `(0, 1]`; `T05` (`'int3'`) accepts integers `>= 3`; `T08` (`'int1'`) accepts integers `>= 1`; 21 `'pos'` keys accept `> 0`.
   - Verified `proposed` never masquerades as `approved_value` in either `real_setup` or `real_unlock.load_approved_values()`.
   - Blocked non-ISO `approved_at` strings/types and AI/unknown `approved_by` actors (`ai`, `agent`, `codex`, `codex8`, `claude`, `gemini`, `gpt-4`, `bot`, `llm`, `copilot`, `assistant`, unknown/whitespace-padded IDs).
   - Verified `os.replace` failure preserves existing catalog & unlock file bytes and removes temporary `.tmp` files.
   - Verified saved files reload cleanly in `real_unlock.load_approved_values()` and `real_unlock.real_catalog_status()`.
   - Verified `RealUnlockEditor.load()` discards stale valid selection when a subsequent invalid file is loaded.
3. **CLI (`scripts/ivn_setup_clinic.py` via subprocess)**:
   - Verified `--write-templates` produces blank non-loadable templates and refuses to overwrite existing templates.
   - Verified `--validate-catalog` and `--validate-unlock` exit non-zero on blank templates, invalid JSON, or `T24` pair mismatch (even without `--install`), exit 0 read-only on valid pairs, and install atomically with `--install`.

## 3. Execution Verification Results

1. **Interpreter `ivn` resolution**:
   - `.venv/bin/python` (`PYTHONPATH="$PWD"`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V216/ivn/__init__.py`
   - `PythonSlicer` (`PYTHONPATH="$PWD"`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V216/ivn/__init__.py`
2. **Targeted pytest (`-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`)**:
   - `tests/test_audit_v216.py`, `tests/test_v2_16_real_setup.py`, `tests/test_v2_03_catalog_sleeve_kit.py`, `slicer/ImplantVN/tests/test_real_unlock.py`, `slicer/ImplantVN/tests/test_session_state.py`, `slicer/ImplantVN/tests/test_session_adapter.py`, `slicer/ImplantVN/tests/test_slicer_shell.py`: **489 passed in 8.86s**.
3. **Real Slicer 5.8.1 Qt/MRML (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`)**:
   - `scripts/slicer_l5_widgets_check.py` on `real_lower` and `real_upper`: exited 0 (`8m29s`); `M4-01`, `M2-04`, `M2-02`, `M7-02/M7-03`, `M7-04`, `M6-03 preview`, `M6-03 export` all **PASS** on both cases.
   - `SessionPanel -> RealSetupDialog` live check in Slicer 5.8.1 (`--no-splash --no-main-window`, isolated temp `IVN_REAL_CATALOG_FILE`/`IVN_REAL_UNLOCK_FILE`): `SLICER_REAL_SETUP_DIALOG_CHECK: PASS` (no crash/traceback; dialog visible; blocks 29/29 missing and blank templates; saves valid pair and reloads 29/29 thresholds + catalog via `real_unlock`).
4. **Portability & WP Gate**:
   - `scripts/check_portability.py`: `OK: 0 portability violations found.`
   - `scripts/check_wp_gate.py --wp AUDIT-V216 --base team/V2-16`: verified after creating `AUDIT-V216_DONE.md`.

## 4. Findings (P0 / P1 / P2)

- **P0**: None.
- **P1**: None.
- **P2 (3 non-blocking observations)**:
  1. **Per-file atomic replacement (no dual-file rollback)**: `ivn/real_setup.py:install()` replaces `catalog` and `unlock` via sequential per-file `_write()` (`os.replace`) calls. If the second `os.replace` raises `OSError` during a dual-file `--install`, the first file remains updated. Documented in `install()` docstring and `V2-16_DONE.md`; `check_pair` runs before either write and `real_unlock` re-validates on load.
  2. **Implicit default `approved_by` on blank rows**: `_check_threshold()` maps `None` or whitespace-only `approved_by` to `"BAC-SI-TAI-MAY"` (matching `real_unlock.py:223-224`), so per-row `approved_by` omission is permitted as long as `approved_value` and ISO `approved_at` are valid.
  3. **Optional `available_drill_lengths_mm`**: `validate_catalog()` allows `available_drill_lengths_mm` to be omitted/`None` (consistent with `DrillKitSpec`), while rejecting empty `[]`.
