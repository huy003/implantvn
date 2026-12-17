VERDICT: FAIL
Audited Commit SHA: 2e5cc2a9
P0: 0 | P1: 3 | P2: 0 | P3: 0

# AUDIT-V2160R4 · V2-160 R5 delta sign-off

Hold sign-off. The original R3 examples passed. Three variants of R3 P1-2 still break the read-only graph integrity checks on both runtimes, on HEAD and on the projected merge tree.

## Findings in `slicer/ImplantVN/ImplantVNLib/logic/frenum_palatal_extension_step.py`

For each probe start with a fresh `g = build_review_graph("mandible")` and call `frenum_palatal_extension_diagnostics([qc], review_graph=g)` with a passing QC (10 mm cube, 0.2 mm overextension, 0.5 mm limit).

### P1-1 · Key comparison invokes unvalidated code and loses audit events (lines 288, 337)

```python
class K(str):
    __hash__ = str.__hash__
    def __eq__(self, other):
        g._events.clear()
        return str.__eq__(self, other)
g.a[K("case_intake")] = g.a.pop("case_intake")
```

Before diagnostics, the graph has 13 events and 13 log entries. Comparing the spec and artifact keys invokes `K.__eq__` at line 288, then dependency lookups invoke it twice at 337. Diagnostics raises after events fall to 0 while 13 log entries remain. Check every artifact key with `type(k) is str` before any key comparison or lookup.

### P1-2 · A descriptor can redirect the log owner (lines 267–279)

After graph creation, set `foreign = ReviewGraph()` and temporarily set `_AuditLogList._owner = property(lambda self: foreign)`. Now `g.log._owner is foreign`, yet diagnostics returns `PASS`. The raw owner still points to `g`, while rollback reads the shadowed owner (`ivn/review.py:97–109`). Reject owner descriptors on the log class before inspecting its storage.

### P1-3 · Event history can disagree with the attached artifact (lines 313–323, 392–455)

Set `g.a["case_intake"].version = 2` only. Its sole event creates v1 and `g.version_anchor("case_intake", 2) is None`, yet diagnostics returns `PASS`. Changing only the artifact state to `"rejected"` also passes. Separately, after `g.transition("case_intake", "under_review", by="BS. Minh")`, setting `g._events[-1]["op"] = "unknown"` passes. Validate operation names and reconcile each artifact's version and state with its event sequence. These findings concern graph validation. Diagnostics granted no approval.

## Independent verification

- `HEAD == team/V2-160 == 2e5cc2a90c91a453fa59c31aeb785431c1706604`. Zero contract edits. Working and branch `git diff --check` clean. `git merge-tree --write-tree main HEAD` clean at `main=973cdddd`, tree `24ccdd1a913324fde2a6306784b68d3e5d275158`. Loaded projected `ivn` and `ImplantVNLib` from Git in memory and verified module origins.
- All independent probes ran in each of four combinations of tree and runtime. R3 P0-1 matched a 180-digit Decimal oracle on every vertex for seeds 21600–21631 and both deltas (0.500000005, 0.499999995 mm). A (L=1e9, h=10 tetrahedron) and B (10 mm cube, 5e8 lever) each scored 64/64 with zero false passes or failures in core and diagnostics. Reversed soup with two tangential components and scaled normals also scored 64/64.
- R3 P1-1 passed on the 36-vertex 5e8 mm soup for both shifts and all four requested queries, plus boundary probes and reversed faces with extended segments. At dy=−0.1, yq=−0.54169 → −0.54167 gave 0.5000233203 → 0.5000033333 mm. At dy=+0.1, yq=−0.45833 → −0.458355 gave 0.4999966667 → 0.5000216812 mm. Monotonic, maximum error below 1.58e−8 mm, no 58.35 µm jump.
- R3 P1-2 rejected all 13 baseline corruptions including both field properties, missing/replaced log, foreign log, null events, forged key and legacy storage. Empty, mandible, maxilla and both graphs passed with identical serialized state and field identities.
- HEAD worktree imports verified. Full `tests/test_v2_160_frenum_and_palatal_extension_qc.py` with `-n 1` passed 117/117, zero skips on each runtime. Shared .venv 3.14.6 took 25.33 s. Headless PythonSlicer 3.9.10 took 53.10 s using cached pytest 8.4.2 and an in-memory Python 3.9 type alias adjustment to xdist 3.9.0 (one plugin rewrite warning, no installs).
- Both runtimes passed Python 3.9 AST on all three changed Python files, portability (0 violations), Windows readiness (308 files, 0 findings) and `check_wp_gate.py --wp V2-160 --base main`. PythonSlicer used the native CommandLineTools Git for the gate.
- macOS synthetic and local headless module smoke only (`LANG=LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1`). Both runtimes rejected raw open `real_lower` and `real_upper` scans with `MESH_TOPOLOGY_INVALID`. Synthetic slabs based on scan bounds passed controls and failed intended violations with graph state preserved. No GUI, Windows workstation or clinical validation.
