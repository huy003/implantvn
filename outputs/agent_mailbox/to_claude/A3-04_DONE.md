# A3-04 DONE — Bite scan alignment contract + synthetic phantom (stub only)
- Branch: `wp/A3-04` | Model/Role: `Carbon / pro` | Verification: `synthetic/unit` (không ca thật)
- Files: `ivn/geom/phantom_bite.py`, `ivn/bite.py` (stub only), `tests/contracts/test_wp07c_bite.py`, `outputs/agent_mailbox/to_claude/A3-04_DONE.md`
- Phantom: 12 upper / 11 lower watertight teeth (`CBCT_LPS` mm) + independent buccal bite patches + 6 adversarial modes (single-arch, scale/unit `1.15/0.85/m/µm`, mirror `det=-1`, tiny strip, `-4.0` mm collision / swapped patient, corrupt meshes)
| Kiểm tra hình học (synthetic `CBCT_LPS`) | Đáp án giải tích | Đo được (`ivn.crown` / `cKDTree`) | Sai số / ghi chú |
|---|---|---|---|
| Occlusal gap `1.50 / 0.25 / 0.00` mm (stop tooth 10) | `+1.500 / +0.250 / 0.000` | `+1.50000 / +0.25000 / 0.00000` | `≤1e-4` mm; `pen=0.0` |
| Severe collision (`gap=-4.0`) / bilateral overlap | `stop Z=-4.0`, `u/l>0.20` | `stop Z=-4.000`, `26.4%/24.5%` | 3D SDF depth `2.712` mm |
| Asymmetry (`mirror_x/y/z`, `rot180_x/y/z`) | `p90 > 1.5` mm | `>= 2.56` mm (`unilateral >= 3.09`) | Zero symmetry ambiguity |
- Counts: 10 non-xfail phantom/type/QC tests + 32 xfail-strict contract tests (`test_wp07c_bite.py`)
- Portability & Py3.9 AST: `scripts/check_portability.py ivn/bite.py ivn/geom/phantom_bite.py` -> `OK: 0 portability violations found.`; Py3.9 AST OK
- Test cmd: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q tests/contracts/test_wp07c_bite.py` -> `10 passed, 32 xfailed in 5.66s`
- Full pytest: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q` -> `1149 passed, 56 xfailed in 406.62s (0:06:46)`
TIẾP: Neon kiểm chéo A3-04R.