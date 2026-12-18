VERDICT: FAIL
Audited Commit SHA: d737b882
P0: 0 | P1: 3 | P2: 1 | P3: 0

# AUDIT-V2149R — Delta Audit of `team/V2-149` R2 (`d737b882`)

**Hold merge.** Both P0 findings and 7 of 9 P1 findings plus P2-1 from `AUDIT_V2149` are closed, but 3 P1 findings (`#134 ReviewGraph` class/field hardening gaps and lowercase sibling HU F06 bypass `localhu`) and 1 P2 finding (undercut/bottleneck suction-cup false negative) remain open.

## Verification

- Worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2149` at `HEAD 6982bf2d` (prior `AUDIT_V2149.md` preserved atop R2 commit `d737b88253c7811d17fb6d73e6800abd0895b1e7`).
- Scope: 4 WP files only (`ivn/guide_print_support_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/guide_print_support_step.py`, `tests/test_v2_149_guide_print_support_and_orientation_qc.py`, `outputs/agent_mailbox/to_claude/V2-149_DONE.md`). `0` edits in `tests/contracts/`. `git diff --check main...d737b882` clean.
- Static & WP gates passed: Python 3.9.10 AST parse (3/3), `scripts/check_portability.py ivn slicer scripts` (0 violations), `scripts/check_windows_readiness.py ivn slicer scripts` (318 files, 0 findings), `scripts/check_wp_gate.py --wp V2-149 --base main` (OK).
- UTF-8 env (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`) with `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` set to `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`; both runtimes resolved `AUDIT-V2149/ivn/__init__.py`:
  - `.venv` Python 3.14.6 (`pytest -q -n 1 tests/test_v2_149_guide_print_support_and_orientation_qc.py`): **33 passed** in 13.15s (0 skipped).
  - Headless `PythonSlicer` 3.9.10 (cached Py3.9 pytest 8.4.2, zero installs, `-o addopts=""`): **33 passed** in 29.44s (0 skipped).
- **Verification tier:** Synthetic geometry + local headless demo smoke (`real_lower`, `real_upper` with synthetic slab anchored to tooth medians) only — not Slicer GUI, not Windows runtime, not printer-calibrated, and not clinical validation.

## Prior `AUDIT_V2149` Closure Status

| Prior ID | Status | Dual-runtime evidence |
|---|---|---|
| P0-1 (`ReviewGraph` acceptance/hardening) | **Partial** (see P1-1, P1-2) | Fresh/populated/`deepcopy` `ReviewGraph` pass; plain-list `_log_entries`, foreign/extra/`EvilStr` `_owner`, descriptor injection, and replaced `log` property rejected; `object.__getattribute__` and `list.__getattribute__` Py3.9.10-clean. Deleted methods, non-descriptor overrides, and unvalidated fields still bypass. |
| P0-2 (Floating pins) | **Closed** | Floating `(2,0,3)->(2,0,0)`, raised base `(2,0,5)->(2,0,3)`, `z=-100`, and far `(300,300)` all FAIL (`SUPPORT_CONTACT_INVALID`, `fits_build_envelope=False`). |
| P1-1 (`SUP-\uff11` fixture) | **Closed** | Preserves stricter `FORBIDDEN_UNICODE_CATEGORY`; 33/33 pass on both runtimes. |
| P1-2 (Overhang SE(3) invariance) | **Closed** | Clipped 3D Voronoi gives exact `4.850000000` mm (FAIL); `0/16` flips at 1000 mm (`max_err=4.17e-14`) and `0/16` flips at 5000 mm (`max_err=2.33e-13`). |
| P1-3 (Keepout contact/penetration) | **Closed** | Both `z=4.75` (`0.0` mm) and `z=4.7500000005` (`-5e-10` mm) FAIL both `SUPPORT_INTRUDES_INTAGLIO` and `SUPPORT_INTRUDES_SLEEVE_BORE`. |
| P1-4 (Mutating pin generator) | **Closed** | `_snapshot_spec` detaches specs before resuming iterator (`mut_pin_gen` still FAILS with `-0.300`/`-1.300` mm). |
| P1-5 (Cupping check) | **Partial** (see P2-1) | Vertical-walled `6×6×4` recess returns `cup=True`, `SUCTION_CUP_CAVITY_DETECTED` (FAIL); undercut/bottleneck recess returns `cup=False`. |
| P1-6 (Impossible aggregate) | **Closed** | Rejected by `GuidePrintSupportQC.validate` and independently by diagnostics (aggregate checks + process-local HMAC provenance). |
| P1-7 (Masked arrays) | **Closed** | `np.ma.array(..., mask=True)` on verts/faces/intaglio and `np.ma.masked` scalars all rejected (`MASKED_ARRAY_FORBIDDEN`). |
| P1-8 (Lowercase F06 bypass) | **Partial** (see P1-3) | `sitehu`/`sitehu850`/`sitehu_850`/`d2bone`/`bonehu`/`meanhu`/`cbcthu` blocked with zero echo; clean VN controls (`khu_1`, `thu_2`, `phu_1`, `nhu_1`, `chu_1`, `khu_vuc_46`, `thu_nghiem_1`, `phu_hinh_46`, `nhu_cau_1`) pass. Sibling marker `localhu` still bypasses. |
| P1-9 (Untrusted exception leak) | **Closed** | Zero leaks across `EvilStr` on all QC fields, `case_tag`, `failure_reasons`, and patched `validate()` raising secret text. |
| P2-1 (Feasible plate yaw) | **Closed** | `10×1` on `8×8` plate PASS (`7.778175` mm); `7.77×7.77` FAIL (`BUILD_ENVELOPE_EXCEEDED`). Strut angles `29.99°/30.0°/30.01°` remain `PASS/PASS/FAIL`. |

## Open Findings (Reproduced on Both Python 3.14.6 and PythonSlicer 3.9.10)

### P1-1 — `#134 ReviewGraph` / `_AuditLogList` class check allows deleted methods and non-descriptor overrides
- **Location:** `slicer/ImplantVN/ImplantVNLib/logic/guide_print_support_step.py:53-54,160-175`
- **Detail:** `_inspect_review_graph_readonly` iterates only current `cls.__dict__.items()` and rejects changed/new values only if their type MRO defines `__get__`/`__set__`/`__delete__`. It never checks that pinned keys from `_GRAPH_NAMESPACES[cls]` are still present with identity equality, nor rejects non-descriptor overrides (e.g. `None` or a callable object without descriptor protocol injected into methods or CPython type slots).
- **Repro (both runtimes):** All 8 class mutations are ACCEPTED (`attached=True, mutated=False`): `del _AuditLogList.__delitem__`, `del ReviewGraph.add`, `del ReviewGraph.__deepcopy__`, `_AuditLogList.__delitem__ = None`, `ReviewGraph.add = CallableNoDesc()`, `_AuditLogList.__len__ = CallableNoDesc()`, `_AuditLogList.__iter__ = CallableNoDesc()`, and `ReviewGraph.__getattribute__ = CallableNoDesc()`.
- **Required fix:** Require every `(k, v)` in `_GRAPH_NAMESPACES[cls]` to remain present in `cls.__dict__` with `cls.__dict__[k] is v`, and reject any added callable, dunder/slot name, or descriptor on non-builtin classes in `_GRAPH_CLASSES`.

### P1-2 — `ReviewGraph` `_AuditLogList` elements and non-container/auxiliary fields are unvalidated
- **Location:** `slicer/ImplantVN/ImplantVNLib/logic/guide_print_support_step.py:176-201`
- **Detail:** `_inspect_review_graph_readonly` calls `list.__len__(log_entries)` without iterating entries via `list.__iter__(log_entries)` to verify plain `dict` structure, checks only top-level `type(...)` for `_events`, `_retired_decision_seals`, `_graph_nonce`, `_artifact_specs`, `_chain_bindings`, and `_version_bump_ns`, and does not check `g.a` key-to-`Artifact.id` agreement.
- **Repro (both runtimes):** All 8 malformed graphs are ACCEPTED (`attached=True, mutated=False`): `list.append(g._log_entries, "NOT_A_DICT")` (reports `n_log_entries=1`), `g._events.append(object())` (`len(_events) != len(_log_entries)`), `g._graph_nonce = ""` and `"sitehu850"`, `EvilStr`/junk entries in `_version_bump_ns`, `_artifact_specs`, `_chain_bindings`, `_retired_decision_seals.add(123)`, and `g.a["k1"] = Artifact("k2", "guide")`.
- **Required fix:** Validate `_log_entries` items via `list.__iter__` (exact `dict` with plain-`str` keys), `_events` parity/structure, non-empty 32-hex `_graph_nonce`, plain-`str`/typed entries in auxiliary containers, and `k == art.id` (via exact `Artifact.__dict__` inspection) without mutating the graph.

### P1-3 — Lowercase sibling HU marker (`localhu`) bypasses F06 guard with `phi_free=True`
- **Location:** `ivn/guide_print_support_qc.py:168-170`, `slicer/ImplantVN/ImplantVNLib/logic/guide_print_support_step.py:95-99`
- **Detail:** `_guard_id` hardcodes only `"sitehu" in compact or re.search(r"d[1-5]bone", compact)` as its local supplement to `ivn.phi_f06_guard`. Lowercase sibling clinical-region HU labels such as `localhu` pass both `evaluate_guide_print_support_qc(..., case_id="localhu")` and `guide_print_support_diagnostics(q, case_tag="localhu")` and are echoed in the payload with `phi_free=True`.
- **Repro (both runtimes):** `guide_print_support_diagnostics(q0, case_tag="localhu")` succeeds with `payload["case_tag"] == "localhu"` and `payload["phi_free"] is True`.
- **Required fix:** Broaden the local glued-HU suffix guard to cover clinical region/bone/density prefixes (e.g., `site|local|bone|region|ridge|crest|zone|area|tissue|implant|cortical|trabecular|mean|median|min|max|avg|peak|cbct|voxel|density` + `hu`) without triggering on clean Vietnamese words (`khu_1`, `thu_2`, `phu_1`, `nhu_1`, `chu_1`, etc.), preserving zero-echo errors.

### P2-1 — Undercut / inward-tapered ("bottleneck") suction-cup cavities return `suction_cup_detected=False`
- **Location:** `ivn/guide_print_support_qc.py:1779-1784`
- **Detail:** Cup detection triggers only when `down_faces` is empty (`if not down_faces: if any(dot_down[fid] < -1e-9 ...): cup_detected = True`). When an unvented recess has inward-leaning walls (anatomical undercut / bottleneck cavity narrower at the top rim than at the floor), the inner wall triangles incident to the floor have `dot_down > 1e-9`, making `down_faces` non-empty and suppressing `cup_detected`.
- **Repro (both runtimes):** A closed manifold `10×10×5` block (`z=5..10`) with an unvented recess floor `[2,8]²` at `z=6` tapering inward to rim `[2.5,7.5]²` at `z=10` returns `mesh_topology_valid=True, suction_cup_detected=False, n_print_islands=2, n_unsupported_islands=1` (likewise with `z_bot=0, z_floor=0.5, z_top=5`: `cup=False`).
- **Required fix:** Distinguish upward-facing cavity floor faces from downward-facing inner undercut walls (or check whether an upward-facing local-minimum face belongs to an unvented basin regardless of incident inward-leaning wall normals).
