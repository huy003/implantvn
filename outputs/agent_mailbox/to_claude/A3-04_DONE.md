# A3-04 DONE — Bite scan alignment contract + synthetic phantom (A3-04R fixes)
- Branch: `wp/A3-04` | Model/Role: `Carbon / pro` | Verification: `synthetic/unit` (không ca thật)
- Files: `ivn/geom/phantom_bite.py`, `ivn/bite.py` (stub only), `tests/contracts/test_wp07c_bite.py`, `outputs/agent_mailbox/to_claude/A3-04_DONE.md`
- A3-04R fixes: ray-project buccal patches onto triangulated tooth surface (`max<=7.5e-15` mm zero chordal bias) + ipsilateral unilateral `(7..11)` & `subdivisions` threading; explicit `bite_anchors_*` order/frames + positive/bool tests; residual direction + SDF/TRE/scale/det/provenance/gate-domain checks + split `unit_*` (`BiteError`) vs `scale_*` (`passed=False`)
| Kiểm tra hình học (synthetic `CBCT_LPS`) | Đáp án giải tích | Đo được (`_MeshQueryAccel` / `ivn.crown`) | Sai số / ghi chú |
|---|---|---|---|
| Clean bite->arch surface bias / vertex gap | `0.000` / `>0.01` | `max=7.54e-15` / `min=0.0383` mm | Zero chordal bias, distinct verts |
| Occlusal gap `1.50 / 0.25 / 0.00` mm (tooth 10) | `+1.500 / +0.250 / 0.000` | `+1.50000 / +0.25000 / 0.00000` | `≤1e-4` mm; `pen=0.0` |
| Unilateral `(7..11)` asymmetry (`mz`..`r180x`) | `p90 > 1.5` mm | `2.73` .. `16.04` mm (`u/l=0.120/0.131`) | Zero symmetry ambiguity |
- Counts: 10 non-xfail phantom/type/QC tests + 36 xfail-strict contract tests (`test_wp07c_bite.py`)
- Portability & Py3.9 AST: `scripts/check_portability.py ivn/bite.py ivn/geom/phantom_bite.py` -> `OK: 0 portability violations found.`; Py3.9 AST OK
- Test cmd: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -v tests/contracts/test_wp07c_bite.py` -> `10 passed, 36 xfailed in 6.53s`
- Full pytest: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q` -> `1149 passed, 60 xfailed in 305.90s (0:05:05)`
TIẾP: Neon kiểm chéo lại A3-04R trên wp/A3-04.