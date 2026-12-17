VERDICT: FAIL
Audited Commit SHA: 6cf9c990
P0: 0 | P1: 2 | P2: 2 | P3: 0

# AUDIT-V2158R — Delta Audit of `team/V2-158` R2 (`6cf9c990`)

**Hold merge.** Commit `6cf9c990` closes `P0-1`, `P1-1`, `P1-2`, `P1-3`, `P1-6`, `P2-2`, and the original extreme-strain `P2-1` flips, and both runtimes pass all 33 tests with zero skips. However, two blocking `P1` findings (`#134 ReviewGraph` validation bypasses and sibling lowercase F06/HU leaks) remain open, and R2 introduced a realistic exact-boundary `SE(3)` invariance flip (`P2-1`).

> **Verification tier:** Synthetic unit/adversarial probes and local headless demo smoke (`real_lower`, `real_upper` mask-derived anchors with synthetic resin/cycle inputs) only. No physical sterilization, clinical validation, GUI, or Windows workstation run.

## Prior `AUDIT_V2158` Finding Closure

| Prior ID | Status | Evidence (`E` = `ivn/guide_sterilization_qc.py`, `S` = `slicer/ImplantVN/ImplantVNLib/logic/guide_sterilization_step.py`) |
|---|---|---|
| `P0-1` | **CLOSED** | `exposure_min > 0` and exact `121.0`/`134.0` °C enforced in `E:518-563`, `S:318-326` including tampered `q.cycle` with all `.validate()` disabled (both runtimes). |
| `P1-1` | **CLOSED** | Exact `type(value) is np.ndarray` in `E:194,223,273,354` rejects `np.ma.masked`, `MaskedArray`, object-array masks, and `ndarray` subclasses (both runtimes). |
| `P1-2` | **CLOSED** | Pairwise `math.dist <= 1e-9` mm rejects coincident anchors in `E:632-633`, `S:425-426` (including `.validate()` disabled); single-sleeve `PASS` preserved. |
| `P1-3` | **CLOSED** | `S:602-603` rejects mixed `case_id` across rows while allowing independent `case_tag` display alias. |
| `P1-4` | **OPEN (`P1-1`)** | Original 6 repros now reject, but deleted methods, non-descriptor class overrides, extra `_AuditLogList.__dict__` keys, and 5 unchecked `ReviewGraph` fields bypass. |
| `P1-5` | **OPEN (`P1-2`)** | `"sitehu"`/`"sitehu850"` now reject without echo, but `E:133-135` only matches `r"sitehu|d[1-5]bone"`, letting 11 sibling lowercase HU markers pass and echo 5x. |
| `P1-6` | **CLOSED** | Fullwidth-digit rejection and NFKC duplicate site tests split cleanly; 33/33 pass on both runtimes with zero weakened negative controls. |
| `P2-1` | **PARTIAL (`P2-1`)** | 0/500 axial and 0/250 planar flips on extreme-strain zero-budget stress up to `1e6` mm, but `E:778,830` / `S:431,440` broke exact-boundary `SE(3)` invariance. |
| `P2-2` | **CLOSED** | Exact `tuple`/`list`/`np.ndarray` checks in `E:273,283,337,354,357` and `S:584` reject generators and `list` subclasses without iteration or echo. |

## Open Blocking Findings

### P1-1 · `#134 V2-138 ReviewGraph` guard bypassed by deleted methods, non-descriptor overrides, extra log keys, and unchecked fields
- **Location:** `slicer/ImplantVN/ImplantVNLib/logic/guide_sterilization_step.py:40-49, 108-136`
- **Root cause:**
  1. Lines 119-123 iterate only current `vars(base).items()` and reject only changed descriptors (`__get__`/`__set__`/`__delete__`). Deleting methods or setting non-descriptor class attributes passes undetected.
  2. Line 134 checks `storage.get("_owner") is not graph` instead of requiring exact `{"_owner"}` plain-`str` keys on `_AuditLogList.__dict__`.
  3. Only `a`, `_events`, and `_log_entries` are type-checked; `_artifact_specs`, `_chain_bindings`, `_retired_decision_seals`, `_version_bump_ns`, `_graph_nonce`, `g.a` values, and `list.__len__(log) == list.__len__(_events)` are unchecked.
- **Verified bypasses (all returned `PASS` on both `.venv` 3.14.6 and `PythonSlicer` 3.9.10):**
  - Deleted methods: `del _AuditLogList.__delitem__`, `del ReviewGraph._topology_ok`
  - Non-descriptor overrides: `_AuditLogList._owner = None`, `_AuditLogList.__delitem__ = None`, `ReviewGraph._topology_ok = None`
  - Extra log storage key: `g._log_entries.__dict__["extra"] = "x"`
  - Corrupted fields/state: `g._artifact_specs = None`, `g._chain_bindings = None`, `g._retired_decision_seals = None`, `g._version_bump_ns = None`, `g._graph_nonce = 123`, `list.append(g._log_entries, {"t": "forged"})`, `g.a["seg"] = "not_artifact"`
- **Required fix:** Pin exact key-sets and member identity (`vars(base).keys() == orig.keys()` and `vars(base)[k] is orig[k]`) on all non-builtin MRO classes of `ReviewGraph` and `_AuditLogList`; require exact `{"_owner"}` plain-`str` key in raw `_AuditLogList.__dict__` (note Python 3.9.10 has `list.__getattribute__ is not object.__getattribute__`; verify compatibility and inspect log items via built-in `list.__len__`/`list.__iter__`); validate exact container/scalar types of all 8 `ReviewGraph` fields (plain-`str`-key dicts, `set`, non-empty exact `str` nonce, `Artifact` values, and log/events length consistency).

### P1-2 · Sibling lowercase glued HU density markers bypass local F06 guard and echo 5x
- **Location:** `ivn/guide_sterilization_qc.py:133-136`, `slicer/ImplantVN/ImplantVNLib/logic/guide_sterilization_step.py:19, 88-101`
- **Root cause:** `_has_glued_density_label` only checks `re.search(r"sitehu|d[1-5]bone", folded)`, targeting solely the literal example in `AUDIT_V2158`.
- **Verified bypasses (both `.venv` 3.14.6 and `PythonSlicer` 3.9.10):** Passing any of `casehu`, `casehu850`, `guidehu`, `guidehu850`, `resinhu`, `resinhu850`, `toothhu850`, `sleevehu850`, `cyclehu850`, `jawhu850`, or `zonehu850` across `resin_code`, `cycle_id`, `site_id`, `case_id`, and `case_tag` returns `PASS` with `phi_free=True` and echoes the marker five times.
- **Clean VN controls:** `khu_1`, `thu_2`, `phu_1`, `nhu_1`, `khu1`, `thu2`, `phu1`, `nhu1` all pass on both runtimes; zero echoing observed on rejected hostile inputs. (Pre-existing `ivn/phi_f06_guard.py` blocks camelCase `KhuVuc_46`/`ThuNghiem_2`; unchanged by V2-158.)
- **Required fix:** Generalize lowercase/mixed glued HU density detection (ideally centrally or via word/domain-boundary + `<prefix>hu\d+` / non-VN `...hu` patterns) without falsely blocking clean Vietnamese syllables (`khu_1`, `thu_2`, `phu_1`, `nhu_1`, etc.), maintaining zero echo.

## Open Non-Blocking Findings

### P2-1 · R2 exact-boundary `SE(3)` invariance regression on coordinate-aligned build axis
- **Location:** `ivn/guide_sterilization_qc.py:773-781, 830-832`, `slicer/ImplantVN/ImplantVNLib/logic/guide_sterilization_step.py:431, 440-442`
- **Root cause:** `_projection_roundoff_mm` returns `0.0` when `axis.count(0.0) == 2`, making `slack = min(_ulp_tol(max_arch_thr), noise * max(strain_xy, strain_z))` collapse to `0.0` for `build_up_axis_lps = (0, 0, 1)` while rotated axes receive `slack > 0`.
- **Verified repro (both runtimes):** `span = 40.0` mm, `linear_thermal_warpage_pct_xy = 0.14` %, `planned_cycles = 1`, `max_arch_span_drift_mm = 0.056` mm (`drift - thr = +6.94e-18` mm) returns **`FAIL` (`ARCH_SPAN_WARPAGE_EXCEEDED`)** unrotated and **`PASS`** under rigid rotation (`R` at `T=0` and `T=1000` mm). Same flip observed at spans `10, 20, 30, 60, 70` mm at `0.14%`.
- **Required fix:** Use `_ulp_tol(max_arch_thr)` whenever `max_arch_thr > 0` (matching all other thresholds at `E:860-878`, `S:458-473`) and `0.0` slack only when `max_arch_thr == 0.0`.

### P2-2 · Zero `max_certified_exposure_min` accepts positive `exposure_min <= 1e-9`
- **Location:** `ivn/guide_sterilization_qc.py:397, 466, 862-864`, `slicer/ImplantVN/ImplantVNLib/logic/guide_sterilization_step.py:277, 460-461`
- **Verified repro:** `evaluate_guide_sterilization_qc(A(max_certified_exposure_min=0.0), C(exposure_min=5e-10), ...)` returns `PASS` because `_ulp_tol(0.0) == 1e-9`. Either require `max_certified_exposure_min > 0` or apply zero slack when `max_certified_exposure_min == 0.0`.

## Verification Record

- **Git / Contracts:** Audited `6cf9c990` (worktree HEAD `bd572a12`); `git diff --stat main...6cf9c990` shows 4 files added (`ivn/guide_sterilization_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/guide_sterilization_step.py`, `tests/test_v2_158_guide_sterilization_and_thermal_warpage_qc.py`, `outputs/agent_mailbox/to_claude/V2-158_DONE.md`), `0` edits in `tests/contracts/`, `git diff --check main...HEAD` clean.
- **Static & WP Gates:** Python 3.9 `ast.parse` passed on all 3 changed `.py` files; `check_portability.py ivn slicer scripts` = 0 violations; `check_windows_readiness.py ivn slicer scripts` = 0 findings (318 files); `check_wp_gate.py --wp V2-158 --base main` = PASS.
- **Dual-Runtime Pytest (UTF-8 env, local demo bundle env vars, worktree imports verified):**
  - `.venv` Python 3.14.6 (`-q -n 1 -rs`): **33 passed** in 12.61s (0 skipped).
  - Headless `PythonSlicer` 3.9.10 (cached pytest 8.4.2, `-q -o addopts="" -rs`): **33 passed** in 25.51s (0 skipped).
