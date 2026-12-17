VERDICT: FAIL
Audited Commit SHA: 5aa78932
P0: 0 | P1: 1 | P2: 1 | P3: 0

# AUDIT-V2151R · Delta Sign-Off (`team/V2-151` R2)

**Hold merge.** 8/9 prior findings (`P1-2..P1-6`, `P2-1`, `P2-2`, `P3-1`) are closed across both runtimes and the projected merge with `main`, but `#134 V2-138 ReviewGraph` hardening in `placement_deviation_step.py` retains a P1 `_AuditLogList` ownership/immutability bypass and a P2 `ReviewGraph` MRO descriptor gap.

## 1. Git, Gates & Dual-Runtime Execution
- **Git & contracts:** `HEAD == team/V2-151 == 5aa78932758d1d604d7ee63bad07ae057d8880a7`; `main == 9d91bb54` (post-`#161`). `0` edits in `tests/contracts/`; `git diff --check main..HEAD` clean; `git merge-tree --write-tree main HEAD` clean (`ac479b471bccc9bc0e5c0db26af38c91e7387205`). No checkout/merge; no packages installed.
- **Targeted pytest (zero skips, `LANG=LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1`, demo bundles set):**
  - `.venv` Python 3.14.6 (`-n 1`): **64 passed** (11.19s branch; 11.00s projected merge `ac479b47`).
  - Headless `PythonSlicer` 3.9.10 (cached pytest 8.4.2, serial): **64 passed** (24.84s branch; 22.53s projected merge `ac479b47`).
- **Static & gate checks:** Python 3.9 AST parse 3/3 OK; `check_portability.py ivn slicer scripts` 0 violations (branch & merge); `check_windows_readiness.py ivn slicer scripts` 0 findings (316 branch / 318 merge files); `check_wp_gate.py --wp V2-151 --base main` OK.

## 2. Independent Replay & Remaining Findings
- **Closed (verified on both 3.14.6 & 3.9.10, branch & projected merge):** `P1-2` fullwidth rejection & NFC/NFD dup; `P1-3` near-antiparallel `h=1e-6, 1e-5, 1.00005e-5` (`~30° -> FAIL` including `Rx(7°)+(1000,0,0)`) & `h=0` (`UNKNOWN`/`CLOCKING_TRANSPORT_AMBIGUOUS`, 0/24 SE(3) flips across `len=10/4/1/0.1 mm` at `1000–5000 mm`); `P1-4` missing/partial hex indices fail-closed `UNKNOWN` (`FAIL` overrides `UNKNOWN`); `P1-5` `main`'s `ivn/phi_f06_guard.py` + V2-151 entry points reject `x.a.m_850`, `R46Xam850`, `0x0010|0x0020`, `DICOM (0x0010,0x0020)=TEST`, `0010|0020=TEST`, `Test^Example` with zero echo while preserving `exam_123` & Vietnamese labels; `P1-6` `datetime64`/`timedelta64` rejected; `P2-1` forged boundary PASS rejected (core + diagnostics + all 4 `validate` patched out); `P2-2` `Broken()` zero-echo & `UserList`/`deque` rejected; `P3-1` ULP boundary documented; analytic (`<1e-13`), 48 SE(3) `1000–5000 mm` (`<1e-11 mm`, `<1e-10°`), 108 rotations, `1e-320`/`1e200`/`1e305` scales; valid fresh/populated `ReviewGraph` & `None` preserved unmutated; `K(str)` in `g.a` & `EvilStr` in `g.__dict__` rejected without triggering `__eq__`; legacy `{a,log}`, deleted/replaced `ReviewGraph.log`, foreign log, and subclasses rejected.

### `P1-1` (`slicer/ImplantVN/ImplantVNLib/logic/placement_deviation_step.py:303-315, 329`) — `_AuditLogList._owner` & `__iter__` overrides bypass foreign-log rejection, record validation, and read-only immutability
- **Root cause:** Line 304 uses `vars(log_entries)` and line 307 uses `getattr(log_entries, "_owner", None)` instead of reading `object.__getattribute__(log_entries, "__dict__")` directly and forbidding `_owner`/`__dict__` descriptors on `_AuditLogList` (and requiring `log_state.keys() == {"_owner"}`). Lines 312 & 329 iterate/measure `log_entries` via `_AuditLogList.__iter__`/`__len__` instead of `list.__iter__`/`list.__len__`.
- **Repros (verified on both 3.14.6 & 3.9.10, branch & projected merge `ac479b47`):**
  1. *Foreign-log forge:* `g1, g2 = ReviewGraph(), ReviewGraph(); g1.__dict__["_log_entries"] = g2.__dict__["_log_entries"]; _AuditLogList._owner = property(lambda s: g1)` → `placement_deviation_diagnostics(q, review_graph=g1)` **succeeds** even though `object.__getattribute__(g1._log_entries, "__dict__")["_owner"] is g2`.
  2. *Read-only mutation:* On populated `g` (2 events), `_AuditLogList._owner = property(lambda s: (g.__dict__["_events"].clear(), g)[1])` → `placement_deviation_diagnostics(q, review_graph=g)` **clears `g._events` (`2 -> 0`)** yet returns `PASS` with `"mutated": False`.
  3. *Class-attr fallback:* `del object.__getattribute__(g._log_entries, "__dict__")["_owner"]; _AuditLogList._owner = g` → **accepted**.
  4. *Hidden corrupt record:* `list.append(g._log_entries, "CORRUPT_NON_DICT"); _AuditLogList.__iter__ = lambda s: iter([])` → **accepted**.
- **Fix:** Capture `_LOG_DICT_DESC`, `_LOG_ITER`, `_LOG_LEN` at import; reject any `_owner`/`__dict__` override on `_AuditLogList` MRO or altered `__iter__`/`__len__`; read `log_state = object.__getattribute__(log_entries, "__dict__")`; require exact `set(log_state) == {"_owner"}` and `log_state["_owner"] is review_graph`; iterate/count via `list.__iter__(log_entries)` and `list.__len__(log_entries)`.

### `P2-1` (`slicer/ImplantVN/ImplantVNLib/logic/placement_deviation_step.py:295-298`) — Incomplete `ReviewGraph` MRO/class descriptor check
- **Root cause:** Only checks `_REVIEW_GRAPH_CLS.__dict__.get("log") is _LOG_PROPERTY`; does not pin `ReviewGraph.__dict__["__dict__"]` or reject descriptors injected on `ReviewGraph` MRO shadowing the 8 instance fields (`a`, `_events`, `_log_entries`, etc., cf. `fixation_pin_step.py:187-192` on `main`).
- **Repro (both runtimes, branch & merge):** `ReviewGraph.a = property(lambda s: [])` (likewise `_events`, `_log_entries`) is accepted by `placement_deviation_diagnostics(q, review_graph=ReviewGraph())`.
- **Fix:** Pin `_REVIEW_GRAPH_CLS.__dict__.get("__dict__")` at import and reject `any(k in cls.__dict__ for cls in _REVIEW_GRAPH_CLS.__mro__[:-1] for k in _GRAPH_FIELDS)`.

## 3. Verification Tier
- **Tier:** Local macOS synthetic probes + `real_lower`/`real_upper` headless smoke (`get_real_bundle` + `estimated_view_pose` + simulated `0.3 mm` lateral, `0.2 mm` shallow, `2.0°` tilt, `5.0°` roll + populated unmutated `ReviewGraph` passed on both `.venv 3.14.6` & headless `PythonSlicer 3.9.10`, branch & merge `ac479b47`). **NOT clinical validation** (no Slicer GUI, no Windows clinic workstation, no clinical approval).
