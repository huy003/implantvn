VERDICT: PASS
Audited Commit SHA: c9791839
P0: 0 | P1: 0 | P2: 0 | P3: 0

# AUDIT-V2149R2 — Delta Audit of `team/V2-149` R3 (`c9791839`)

All 4 `AUDIT_V2149R` findings (P1-1, P1-2, P1-3, P2-1) are closed on both runtimes. No prior P0/P1/P2 control was loosened. I found nothing to hold the merge for.

**Verification tier:** synthetic geometry plus local headless demo smoke only (`real_lower` and `real_upper` with a synthetic slab anchored to tooth medians). This is **not** Slicer GUI, **not** Windows runtime, **not** printer-calibrated, and **not** clinical validation.

## Scope and integrity

- Worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2149`, HEAD `f4057953`. `AUDIT_V2149.md` and `AUDIT_V2149R.md` are preserved. `c9791839..HEAD` touches only those two audit docs.
- `git diff b7eee703..c9791839` changes 4 files: `ivn/guide_print_support_qc.py`, `slicer/.../logic/guide_print_support_step.py`, `tests/test_v2_149_...py` and `outputs/agent_mailbox/to_claude/V2-149_DONE.md`.
- **0 edits** to `tests/contracts/`, `ivn/phi_f06_guard.py` and `slicer/.../logic/review.py`. `ivn/review.py` is also untouched.
- This audit changed no source or test files. Its only write is this report. Nothing was committed, and the working tree is clean apart from this file.

## Verification (UTF-8 env, demo bundle env vars set, worktree root first on `PYTHONPATH`)

| Check | Result |
|---|---|
| `.venv` Python 3.14.6, `pytest -q -n 1 tests/test_v2_149_...py` | **37 passed**, 0 skipped (13.4s) |
| Headless `PythonSlicer` 3.9.10 (cached pytest 8.4.2, `-o addopts=""`) | **37 passed**, 0 skipped (29.2s) |
| Py3.9 AST parse of the 3 changed `.py` files | OK |
| `check_portability.py ivn slicer scripts` | 0 violations |
| `check_windows_readiness.py ivn slicer scripts` | 338 files, 0 findings |
| `check_wp_gate.py --wp V2-149 --base main` | OK |
| `git diff --check main...c9791839` | clean |

The suite grew from 33 to 37 tests. The 4 new tests are the R3 regression tests.

## Closure of `AUDIT_V2149R` findings (own adversarial probes, run on both runtimes)

Probe scripts are in the conversation scratch directory. Results on 3.14.6 and 3.9.10 matched.

### P1-1 and P1-2 — `#134 ReviewGraph` (CLOSED)

- **Layout pinning:** `_storage_layout` runs `copyreg._slotnames` (and `get_type_hints`) before pinning each class's MRO namespace. It excludes `list` and `object`, so it is safe against the Py3.9.10 `list.__getattribute__`. `_check_review_layouts` then requires an exact MRO, an identical key set and `ns[k] is v` for every pinned `(k, v)`.
- **False rejects:** none for legitimate graphs.
  - Accepted on both runtimes: populated, `deepcopy` ×2, the original graph after the copies, `copy.copy`, `get_type_hints(Artifact)`, `inspect.signature`, `dataclasses.replace` and pickle round-trips.
  - Also accepted: a rich graph with transitions, `new_version`, `bind_chain_decision`, 1 chain binding and 4 log entries, plus empty graphs.
- **Class-level mutations:** I ran 430 probes on 3.14.6 and 394 on 3.9.10. For every key in `ReviewGraph`, `_AuditLogList` and `Artifact` I tried `del`, `= None` and `= CallableNoDesc()`. I also added new `None`, callable, `int` and lambda overrides for `__getattribute__`, `__getattr__`, `__setattr__`, `__delattr__`, `__eq__`, `__hash__`, `__len__`, `__iter__`, `__getitem__`, `__contains__`, `__reduce_ex__`, `__getstate__`, `__init_subclass__`, `__slots__` and a plain attribute.
  - All were rejected, including `del _AuditLogList.__delitem__`, `del ReviewGraph.add`, `del ReviewGraph.__deepcopy__` and the non-descriptor overrides.
  - The only "accepted" cases were no-ops where the original value was already `None`: `__annotate_func__` on 3.14 and `Artifact.__hash__` on 3.9 (dataclass `eq=True`).
- **Instance-level tampering:** all rejected.
  - Log entries: plain-list `_log_entries`, a subclass, a non-dict entry, an `EvilStr` key, a `dict` subclass, and `_events` length mismatch or tuple type.
  - Nonce: `""`, `sitehu850`, uppercase, 31/33 characters, non-hex, trailing newline, `EvilStr`, `int`, `None` and `bytes`.
  - Auxiliary containers: `_version_bump_ns` (`EvilStr`, negative, `bool`, `float`), `_artifact_specs` (`EvilStr`, wrong kind, list, `EvilStr` dependency), `_chain_bindings` (empty tuple, 3-tuple, version 0 or `bool`, `EvilStr` id or record key, non-dict record) and `_retired_decision_seals` (`int`, `EvilStr`, tuple).
  - Log owner and graph shape: an extra log attribute, foreign or missing `_owner`, an extra or missing graph field, and a `__class__` swap.
  - Artifacts: `g.a` key ≠ `Artifact.id` (alone and with a matching spec), an `EvilStr` key, a non-`Artifact` value, and a bad artifact `version`, `state`, `id`, `kind`, `depends_on` or extra attribute.
  - No `EvilStr.__eq__` callback fired.
- **Failure-mode note:** my first full run left a fresh graph rejected on 3.14. I traced it to my own probe. Deleting `Artifact.__annotations__` and restoring it with `setattr` does not recreate `__annotate_func__`. This is not a defect in the code under audit; the same `del` probe is correctly rejected.

### P1-3 — DICOM and glued-HU/GV guards (CLOSED)

- **Blocked with zero echo:** 40 of 40 adversarial tokens were blocked on all four surfaces (`case_id`, support pin id, sleeve id, diagnostics `case_tag`), on both runtimes.
  - Glued labels: `localhu`, `Localhu_850`, `LOCALHU_850`, `localHU`, `local_hu`, `local-hu-850`, `sitehu`, `sitehu850`, `jawhu_850`, `Jawhu_850`, `bonehu`, `crestHu`, `ridgehu_900`, `RidgeGV`, `regionhu`, `mandiblehu`, `maxillahu`, `voxelgv`, `meanhu`, `cbcthu`, `d2bone` and `D3Bone`.
  - Fullwidth and zero-width variants: `ｌｏｃａｌｈｕ`, `Ｌｏｃａｌｈｕ_850` and `sitehu\u200b`.
  - DICOM tags: `0x0002|0x0003`, `0x3006,0x0024`, `3006,0024`, `(0002,0003)`, `00020003`, `0008,0020`, `0010 0010`, `0028_0010` and `0x0042,0x0011`.
- **Clean controls pass:** all 11 required controls plus 6 more (`Hàm dưới: răng 46`, `PRT-46`, `Pin-1`, `Sleeve_A`, `Mandible_46`, `Guide_v2`) pass on all four surfaces.
- **Monkeypatch resistance:** `_build_id_guard` binds its dependencies in a closure. Replacing each of these after import did not open the guard: `_GLUED_HU_PATTERN`, `_DICOM_TAG_PATTERN`, `_COMPACT_DENSITY_PATTERN`, `_VALIDATE_CLEAN_ID`, `_NORMALIZE_UNICODE`, `qc_mod.re`, `unicodedata.normalize` and `step._CHECK_IDENTIFIER`.

### P2-1 — bottleneck and undercut suction cups (CLOSED)

- **Cases that must fail (`suction_cup_detected=True`):** all returned `True` with `mesh_topology_valid=True` on both runtimes, across 8 SE(3) poses each (identity, 6 poses at 1000 mm, one 37° pose about (1,2,3), and a 90° yaw).
  - Raised bottleneck cavities: `[2,8]²→[2.5,7.5]²`, strong taper `[1,9]²→[3,7]²`, mild taper `[2,8]²→[2.1,7.9]²`, deep (floor 5.5) and shallow (floor 9).
  - Plate-seated bottleneck cavities: `z=0..5` with `z_floor=0.5`, and a strong taper with floor 0.3.
  - Vertical `6×6×4` recesses (raised and plate-seated), and a flared funnel.
- **Heightfield controls (5 poses):** an inverted-pyramid pit, which goes through the new mixed-normal winding-number branch, returns `True`. A through V-groove, a half-open V-groove draining at one end, a flat slab and a bump all return `False`.
- **Controls that must pass (`False`):** a vented recess, a solid inward-tapered frustum and a plain box returned `False` across the same poses.

## Observations (not findings)

- **Out of scope, not an R3 change:** capitalized Vietnamese ids such as `Khu_1`, `Thu_2`, `Phu_hinh` and `Chu_ky_1` are rejected by the shared canonical `ivn.phi_f06_guard` with `F06_DENSITY_CLAIM_DETECTED`. The R3 test file documents this. None of the 11 required controls are affected.
- **Inherent limit:** wholesale replacement of the module-level `step._guard_id` function object (`setattr(step_module, "_guard_id", lambda ...)`) bypasses the case-tag guard. That is the same class as replacing `guide_print_support_diagnostics` itself, and R2 behaved the same way. It is outside the pattern-level monkeypatch threat that R3 targets.

## Result

R3 closes P1-1, P1-2, P1-3 and P2-1 with no regressions found. The R2 closures hold, because the 37 tests include them. Merge is not held by this audit.
