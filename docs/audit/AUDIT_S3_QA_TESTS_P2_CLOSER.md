# Independent audit: S3-QA-TESTS-AUDIT-P2-CLOSER

**VERDICT: PASS — P0: 0 | P1: 0 | P2: 0 | P3: 0**

## Rubric diff review

The Lead confirmed `docs/qa/DOCTOR_QA_RUBRIC.md` is authorized in the four-file scope. Its diff makes Persona C Undo/Redo expectations mode-specific: Audit mode requires a command-stack round trip, while Demo preview mode requires local Undo, inactive Redo, and no `ReviewGraph` mutation. This clarifies the existing fail-closed safety requirements and does not weaken export, approval, PHI, or stale-QC protections. No P0/P1 regression found.

## Checks

- **Revision:** `HEAD` is exactly `28ba02b42ad6347ef42c68a0e2160d6b362bae47`.
- **Changed-file scope:** exactly four files differ from `0f42418e`; all four are authorized, including the rubric.
- **Contracts:** no files under `tests/contracts/` differ from `0f42418e`.
- **Python 3.9 syntax / bare except:** `scripts/collect_logs.py`, `tests/test_s3_qa_audit_p2_closer.py`, and `tests/test_v2_201_wire_primary_stability_loading_qc.py` all parse with `ast.parse(..., feature_version=(3, 9))`; none contains a bare `except`.
- **Log, symlink and PHI exclusions:** `collect_logs.py` rejects raw Slicer/SlicerQT logs and clinical/array payload extensions, checks lexical and resolved path components, rejects symlink/reparse paths, prunes forbidden trees, scrubs collected diagnostics, and applies a final archive-member denylist. The added coverage exercises filename variations, Windows-style paths, symlinked targets/directories, simulated junctions, and canaries across every ZIP entry (`tests/test_s3_qa_audit_p2_closer.py:61`, `:174`, `:368`, `:527`).
- **Demo L8 stability QC / ReviewGraph:** the 17-row predicate truth table and Demo `preview_only=True` case cover UNKNOWN, advisory PASS, FAIL, invalid input, and relocking transitions while asserting stable ReviewGraph logs, digest, events, artifact versions/states, step statuses, no approval, and no export (`tests/test_v2_201_wire_primary_stability_loading_qc.py:1034`, `:1154`). The rubric describes this preview Undo/Redo contract (`docs/qa/DOCTOR_QA_RUBRIC.md:45`).
- **Requested tests:** `PYTHONPATH="/Users/dinhphuhuy/Desktop/implant:/Users/dinhphuhuy/Desktop/implant/slicer/ImplantVN:/Users/dinhphuhuy/Desktop/implant/scripts" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -o addopts='' -q tests/test_s3_qa_audit_p2_closer.py tests/test_v2_201_wire_primary_stability_loading_qc.py` → **80 passed, 2 skipped in 24.20s**. The two skips are the optional bundle-dependent cases; no `-n auto` was used.
- **Portability:** `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py` → `OK: 0 portability violations found.`

The automated tests include Qt/session mocks; the two bundle-dependent checks skipped because their demo bundles were not mounted. This audit does not claim a Slicer runtime or clinical validation.
