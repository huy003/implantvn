# A3-05 DONE — Implement `ivn/bite.py` (đã sửa đủ 3 Blocker + 1 Should-Fix từ A3-05R)
- Branch: `wp/A3-05` | Model/Role: `Neon / inherit` | Verification: `synthetic/unit` (không ca thật)
- Files: `ivn/bite.py`, `tests/test_bite_extra.py`, `tests/contracts/test_wp07c_bite.py` (chỉ gỡ xfail), `outputs/agent_mailbox/to_claude/A3-05_DONE.md`
- A3-05R fixes: (B1) SE(3) P2Pl+Tri chirality refinement + Householder/PPF check even w/ planar 3-anchors (`reflect_upper`/`reflect_bite`/`3-anc reflect_lower` -> `det=-1` under `LOOSE_RES`); (B2) arch-wide centered non-Tukey Sim(3) scale verification + fail-closed `_combine_scale_estimates` (`1.06x`/`0.94x`/aniso `(1,1.12,1)` -> `passed=False` under `LOOSE_RES`); (B3) centered `_point_to_plane_step` + centroid pose dedup; (SF) `_reject_nested_bool` for object/list bools.
| Kiểm tra hình học & A3-05R (`CBCT_LPS`) | Đáp án giải tích / Yêu cầu | Đo được | Trạng thái |
|---|---|---|---|
| Clean 5 poses / Shifted world `(+500,-400,+300)` uni `s=999` | `TRE=0.000`, `clr=0.250` mm | `≤6.37e-14` / `5.68e-14` mm; `clr=0.250000` | PASS |
| Occlusal gap `1.50 / 0.25 / 0.00` mm (`ivn.crown` SDF) | `+1.500 / +0.250 / 0.000` | `+1.50000 / +0.25000 / 0.00000` (`pen=0.0`) | PASS |
| Noisy bilat (`0.15` mm) / unilat (`0.10` mm) / anchors | `lTRE ≤ 0.40` mm, deterministic | `0.029–0.046` / `0.094–0.228` / `≤0.25` mm | PASS |
| Adversarial & `LOOSE_RES` (`refl_u/b/3anc`, `1.06/0.94/aniso`) | Fail closed (`det=-1` / `scale=None`) | 100% caught (`det=-1/-1`, `scale=None`, pen `2.71` mm) | PASS |
- Portability & Py3.9: `scripts/check_portability.py ivn/bite.py` -> `OK: 0 portability violations found.`; `scripts/test_py39.py -- -q tests/contracts/test_wp07c_bite.py tests/test_bite_extra.py` -> `73 passed in 141.60s` (Py3.9.6 + numpy 1.26.4)
- Targeted cmd: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q tests/contracts/test_wp07c_bite.py tests/test_bite_extra.py` -> `73 passed in 134.50s` (0 failed, 0 xfailed)
- Full pytest: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q` -> `1272 passed in 309.43s (0:05:09)` (0 failed, 0 xfailed)
TIẾP: Carbon kiểm chéo lại A3-05R trên wp/A3-05.
