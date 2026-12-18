VERDICT: PASS
Audited Commit SHA: 9e8ac95a
P0: 0 | P1: 0 | P2: 0 | P3: 1

**Merge-eligible from this delta audit.** R4 (`9e8ac95a`, inspected in `AUDIT-V2150` HEAD `77895ba3`, which preserves `AUDIT_V2150.md`, `R`, `R2`) closes both `AUDIT_V2150R2` findings on Python 3.14.6 and PythonSlicer 3.9.10 without loosening any cant/Spee/symmetry/ReviewGraph control. Verification tier: **synthetic + local headless demo smoke only** (not GUI, not Windows, not clinical).

## Scope
`git diff 760e115a..9e8ac95a` touches 4 files: `ivn/occlusal_plane_symmetry_qc.py` (1 regex line), `slicer/.../logic/occlusal_plane_symmetry_step.py` (`_storage_layout` + `import copyreg`), the V2-150 test file (+2 tests, 29/30), and `V2-150_DONE.md`. **0 edits** to `tests/contracts/`, `ivn/phi_f06_guard.py`, `ivn/review.py`, `slicer/.../logic/review.py` (empty diff stat; also empty vs `main`).

## Closure Matrix (`AUDIT_V2150R2` → R4)

| Finding | Status | Evidence |
|---|---|---|
| P1-1 `copy.deepcopy(populated ReviewGraph)` bricked `_check_review_layouts()` | **CLOSED** | `_storage_layout` now calls `copyreg._slotnames(base)` for every non-`object`/`list` MRO base *before* snapshotting `dict(vars(base))`, so the lazy `__slotnames__` cache is already pinned and later copy/pickle cannot change a namespace. Probe: populated graph → `deepcopy` ×2, `pickle` round-trip, `deepcopy(Artifact)`, `deepcopy(g.log)`; original, clones, pickle clone, fresh `ReviewGraph()` all `('PASS', attached=True, mutated=False)`; `None` passes unattached; post-tamper original + fresh graph still pass. |
| P2-1 TitleCase glued-HU bypass | **CLOSED** | Regex now `[A-Za-z][a-z]+(?:hu\|gv)` with case-insensitive `[CcKkNnPpTt]\|[Aa]rc` exclusion. `Sitehu`, `Sitehu_850`, `Jawhu`, `Jawhu_850` plus 21 further variants (lowercase, `SITEHU`, `SiteHu_850`, `Sitehu-850`, `Sitehu 850`, `Jawhu.850`, `Sitegv_3`, `Crestgv`, `Cresthu`, `Sitehu850`, `0x0002\|0x0003`, `0x3006,0x0024`, `(0002,0003)`, `0x00020003`, …) rejected zero-echo (identifier absent from message) across `case_id`, `landmark_id`, `case_tag`, including with `_GLUED_F06=None` / `_DICOM_TAG=None` monkeypatched. Clean controls `khu_1`, `thu_2`, `phu_1`, `nhu_1`, `chu_vi_1`, `Răng_16_đỉnh_múi`, `ARCH-U1`, `exam_123`, `Archu` PASS. |

## Hostile Layout Tampering (still strictly FAIL, identical on both runtimes)
`__slotnames__` set to `["poison"]` / `None` / fresh `[]` / deleted (on `Artifact`; `["poison"]` also on `ReviewGraph`, `_AuditLogList`), extra attributes on `Artifact`/`_AuditLogList`, `_AuditLogList.__iter__` override, non-descriptor `ReviewGraph.add`, deleted `add`/`__delitem__`, bad `_graph_nonce` (non-hex, wrong length), corrupt `a` / `_events` / `_version_bump_ns` containers, and a shallow-copied graph sharing the original log (`INVALID_LOG_OWNER`) → all rejected. Probe output byte-identical on 3.14.6 and 3.9.10.

## Findings

- **P3-1 (informational, pre-existing, out of scope)**: TitleCase Vietnamese syllable identifiers `Khu_1`, `Thu_2`, `Chu_vi_1` are rejected end-to-end by the *unchanged* upstream `ivn.phi_f06_guard.validate_clean_identifier` (`F06_DENSITY_CLAIM_DETECTED`), independent of R4's regex (which exempts them; the new test asserts only the regex). Fails closed; lowercase controls pass. Consider an upstream guard follow-up in a later WP; do not block.
- **Note (not a finding)**: in-place mutation of the cached `__slotnames__` list (e.g. `.append`) is not detected because the pin compares identity; it does not affect any decision/ReviewGraph state and the cache is only used by copy/pickle. Reassigning, deleting, or replacing it is rejected.

## Verification Summary
- Env: `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR` / `IVN_EXTERNAL_SAMPLES_DIR` → `.../implantvn/outputs/demo_bundles`, worktree root first on `PYTHONPATH`.
- `.venv` Python 3.14.6 (`-q -n 1`): **152 passed in 18.92s**.
- Headless `PythonSlicer` 3.9.10 (cached pytest 8.4.2, zero installs, `-o addopts=""`): **152 passed in 38.53s**.
- Static/WP gates: Py3.9 `ast.parse` OK on 3/3 changed `.py`; `check_portability.py ivn slicer scripts` 0 violations; `check_windows_readiness.py ivn slicer scripts` 338 files, 0 findings; `check_wp_gate.py --wp V2-150 --base main` OK; `git diff --check main..HEAD` clean.
- Independent adversarial probe script run on both runtimes (outputs identical). No source/test/contract files modified by this audit; nothing committed.
