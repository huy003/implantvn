# A10-10 DONE — Full-chain E2E (`F02 pano` + `F07 reg/bite` -> `planner` -> `decide` -> `options` -> `KB` -> `PDF`)
- Branch: `wp/A10-10` · Model tier: `Carbon / pro` · Verification: `synthetic/unit + real Py3.9 on Mac`
- Files added: `tests/e2e/test_e2e_full_chain.py`, `outputs/agent_mailbox/to_claude/A10-10_DONE.md` (zero existing files modified).
- R46 & R16 chains: `phantom_arch` -> `ivn.pano` (discovers `target_site_fdi` `46`/`16`, zero L/R flip, `draft_ai`) -> `ivn.reg` + `ivn.bite` -> `CaseStore` -> `plan_candidates` driven by `fdi_detected` -> `adapter` parity -> `decide` -> `options`/`ReviewGraph`/`cost` -> `KB.for_case` -> `scripts/ekb_report.py` -> `explain`/`report_guard` -> `report_pdf`.
- Strict PDF checks (`parse_pdf_objects`/`extract_pdf_stream`): `%PDF-`/`%%EOF`, `DejaVuSans`, extracted PDF FDI (`46`/`16`) matches `ivn.pano.target_site_fdi`, intact option codes, 100% numeric grounding vs source JSON.
- Mirrored bite (`reflect_bite`, `det_rotation_bite == -1.0`): `align_bite` `passed=False` -> `_run_full_chain_pipeline` aborts fail-closed BEFORE `plan_candidates`/`decide`/`report_pdf` (`0` calls), `ReviewGraph.can_render()` `False`, KB empty `(0, None)`, zero PDFs generated.
- Standalone E2E (`tests/e2e/test_e2e_full_chain.py`, Py 3.14.6): `4 passed in 22.85s` (`< 120s`; R16 `9.97s`, R46 `6.71s`, mirror-bite `4.43s`, Py3.9 AST `0.01s`).
- Full main suite (`pytest -q`, Py 3.14.6): `1349 passed in 648.78s (0:10:48)` (0 failed, 0 xfailed).
- Real Py3.9 (`scripts/test_py39.py`, `python=3.9.6, numpy=1.26.4, pydicom=2.4.4`): `1414 passed, 14 warnings in 1363.12s (0:22:43)` (0 failed, 0 error).
- Portability (`scripts/check_portability.py tests/e2e/test_e2e_full_chain.py`): `OK: 0 portability violations found.`
TIẾP: Neon kiểm A10-10R.
