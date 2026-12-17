VERDICT: FAIL
Audited Commit SHA: cd8c0ed6
P0: 0 | P1: 1 | P2: 0 | P3: 0

## P1 — Diagnostics accepts a broken #134 ReviewGraph

The R3 valid-graph blocker is closed. Both runtimes still accept forged graphs in `multi_unit_passive_fit_diagnostics(qc, review_graph=g)`. Reproduced with parallel +Z sites 10 mm apart and thresholds (25, 15, 2, 30, 4).

- Set `g = ReviewGraph()`, then `g.__dict__ = {"a": {}, "log": []}`. Diagnostics returns `PASS`, `review_graph_mutated=False` although seven required fields are missing, an extra key exists and `g.log` raises `AttributeError`. Preserving a mandible graph's artifacts and log in that two-key layout also passes.
- On a fresh mandible graph, replacing `ReviewGraph.log` with `[]` hides all 13 events from the public log. Diagnostics still returns `PASS`. Deleting the property also passes. A plain list in `_log_entries` is accepted.
- `slicer/ImplantVN/ImplantVNLib/logic/passive_fit_step.py:47–53,73–90,160–187` permits both schemas and only checks descriptor identity when a descriptor exists. Require the active runtime's exact keys, backing log type and original class property identity. Add regressions for these substitutions. The observed PASS is geometric QC in `draft_ai`. No approval or export was demonstrated.

## Independent checks on both runtimes

- Empty graph, both `build_review_graph` pathways and both `WorkflowGate.graph` pathways passed, including an under-review transition. All eight fields, serialized graph content and field identities stayed unchanged. Test 18 requires rejection of the gate facade itself.
- Rejected replacement properties on `log` and `_log_entries` without invoking them, graph subclass, extra key, each single missing key, each `EvilStr` key substitution, tuple events, forged artifact keys, state/version types and artifact-map keys.
- Full `tests/test_v2_110_multi_unit_passive_fit_and_mua_qc.py -n 1` on macOS, 115 passed and zero skips each. Shared .venv 3.14.6 took 36.91 s. Headless PythonSlicer 3.9.10 took 93.34 s with two xdist rewrite warnings. Used local pytest 8.4.2 and translated xdist 3.9.0's `TestQueue.Item` union to `typing.Union` in memory for Python 3.9. No installs.
- Local `real_lower` and `real_upper` smoke passed in test 19 with requested UTF-8 locale and bundle directory. Four synthetic sites per loaded CBCT_LPS frame gave 80° raw FAIL, 20° corrected divergence and 10° draw PASS. Graph unchanged, ESTIMATED, doctor confirmation required. No GUI, Windows workstation, physical fit or clinical validation.
- Both imported `AUDIT-V2110/ivn/__init__.py`. Python 3.9 AST passed for all three WP Python files. Portability and Windows readiness over `ivn slicer scripts` returned zero violations and zero findings (306 files). `check_wp_gate.py --wp V2-110 --base main` returned OK.

## Delta

HEAD matched `team/V2-110`. Only `passive_fit_step.py` changed in the fix (+42/−9). QC and WP test unchanged from `1b2c0d7e`. Zero contract edits. Working tree, fix and branch passed `git diff --check`. Six EOF warnings in the wider R3 comparison came from main. `git merge-tree --write-tree main HEAD` was clean at both `e61d044d` and `3f661905` after main advanced. Review and workflow sources match both.
