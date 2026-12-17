VERDICT: PASS
Audited Commit SHA: b4183e90
Finding Counts: P0: 0 | P1: 0 | P2: 1 | P3: 0

# AUDIT-V2111R4 · V2-111 R5 delta sign-off

All three R3 blockers closed in the tested matrix on both runtimes. Technical sign-off uses the P0/P1 blocking rule. The standalone SHA has one residual F06 issue already fixed on current `main`.

## P2-1 · Separated gray-value label on the standalone SHA

On both runtimes, use the test file's default analytical phantom and thresholds, set `site_id="x.a.m_850"`, evaluate with `bone_geometry_certified=True`, then call `immediate_socket_engagement_diagnostics(qc, case_tag="x.a.m_850")`. Both output IDs echo the input with `overall_status="PASS"` and `phi_free=True`. The compact patterns at `ivn/socket_engagement_qc.py:283` and `socket_engagement_step.py:280` miss the separated word plus number. This matches `AUDIT_V2169R3` P2-1.

Keep the shared guard fix from `main@0e292d08`. Loading only `ivn/phi_f06_guard.py` from the projected merge tree in memory rejected this input, preserved `exam_123` and passed the matrix below on both runtimes. The full suites ran on unmodified HEAD.

## Independent replay per runtime

| R3 finding | Result |
|---|---|
| P1-1R3 | 74/74 rejected. R3 spells out 48 distinct strings (18 HUraw/GVraw compounds, 5 Vietnamese terms, 25 separators/Unicode). Replayed all 48 and supplied the unnamed 26 as `850 H{sep}U` and `G{sep}V` for each of `+~*,∘∶●◦。∕⁄≈!`. Exact identity of the unnamed originals cannot be verified. All 45 clean R5 labels survived evaluation and diagnostics unchanged in both IDs with PASS and `phi_free=True`. |
| P1-2R3 | 21/21 numeric tags plus the R3 key-value form rejected. For both blocked sets, checked core and UI validators, spec construction, diagnostics case tag and a copied QC with a substituted site ID. Zero input echoes and `__cause__ is None` across 480 rejections. |
| P1-3R3 | 8/8 canonical keys matched. All 16 conflicting PASS/UNKNOWN lists rejected in both orders with zero echo and no cause. Two Vietnamese NFC/NFD pairs and one case pair reach deduplication. Three compatibility and two dash forms also hit the character guard. The suite separately isolates deduplication with validation disabled. |
| #134 V2-138 | `a1fa5e2d` is an ancestor and `ivn/review.py` matches it. A populated ReviewGraph and a WorkflowGate retained artifact state, log identity/type (`_AuditLogList`), entries, events and non-null history digest across PASS, FAIL, UNKNOWN, None and mixed lists. The graph also remained unchanged after the rejection probes. |

## Scope and gates

- HEAD and `team/V2-111` resolved to `b4183e905bbc6653cf2073edcfecf31891cff0ea`. Zero contract changes. The literal `28e1a122..b4183e90` range spans 406 files. Sync `0ad228da` brought 402 from `c0054134` (#151). R5 changed exactly `ivn/socket_engagement_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/socket_engagement_step.py`, `tests/test_v2_111_immediate_socket_engagement_qc.py` and `outputs/agent_mailbox/to_claude/V2-111_DONE.md`. The branch diff also contains four prior V2-111 audit reports.
- `git merge-tree --write-tree main HEAD` exited 0 at `main@0e292d08` (tree `01366c74`). `git diff --check` passed for the workspace, R5, `main...HEAD` and projected changes over main. The literal full range exited 2 with the same six extra EOF blank lines as the sync alone in V2-103/106/108/115/120/133 tests.
- Both runtimes resolved `ivn`, guard, review, QC and step under `AUDIT-V2111`. Python 3.9 AST parse 3/3, portability 0 violations and Windows readiness 302 files / 0 findings over `ivn slicer scripts`. `check_wp_gate.py --wp V2-111 --base main` OK on both. For PythonSlicer, used CommandLineTools Git directly on PATH and verified the gate saw all eight branch files.
- Full V2-111 test file with `pytest -n 1 -p no:cacheprovider -q -rs` and zero skips on each runtime. Shared .venv 3.14.6 passed 41 in 18.41s. Headless PythonSlicer 3.9.10 passed 41 in 35.58s with one plugin rewrite warning. Slicer used existing pytest 8.4.2 from `/private/tmp/audit41r/pt` and shared xdist 3.9.0 with its Python 3.10-only queue type alias expressed as `typing.Union` in memory. Independent serial Slicer rerun without xdist passed 41 in 35.08s. No package or source edits.

## Verification tier

Synthetic analytical probes plus headless module smoke on both local BlueSky bundles via `IMPLANTVN_DEMO_BUNDLE_DIR`, UTF-8 locale and `PYTHONUTF8=1`. Both runtimes measured identical values. The smoke loads real volume grids and constructs synthetic bone/socket masks on them.

| Bundle | Spacing mm | Uncertified / certified / transformed | Apical / gap / plate mm | Palatal fraction |
|---|---:|---|---|---:|
| real_lower | 0.200 | UNKNOWN / PASS / PASS | 4.500 / 1.579572 / 2.000 | 1.0 |
| real_upper | 0.350 | UNKNOWN / PASS / PASS | 4.575 / 1.435234 / 2.100 | 1.0 |

Maximum absolute metric drift after rigid transformation was below `4.14e-14`. No anatomical segmentation validation, GUI run, Windows workstation test or clinical acceptance. Outputs remain research-only.
