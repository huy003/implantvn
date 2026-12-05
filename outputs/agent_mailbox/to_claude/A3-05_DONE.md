# A3-05 DONE — Implement `ivn/bite.py` (rigid SE(3) bite alignment in `CBCT_LPS`)
- Branch: `wp/A3-05` | Model/Role: `Neon / inherit` | Verification: `synthetic/unit` (không ca thật)
- Files: `ivn/bite.py`, `tests/test_bite_extra.py`, `tests/contracts/test_wp07c_bite.py` (gỡ xfail), `outputs/agent_mailbox/to_claude/A3-05_DONE.md`
- Reused: `ivn.frames` (`apply`/`assert_rigid`), `ivn.mesh_qc` (`check_mesh`/`check_units`), `ivn.reg` (Kabsch/P2Pl/IRLS/scale/chirality), `ivn.crown` (`signed_distance_mesh_to_mesh` + `_MeshQueryAccel`); zero clinical defaults (`THAM_SO_MO`), `review_status="draft_ai"`, zero LPS sign flips.
| Kiểm tra hình học / Adversarial (`CBCT_LPS`) | Đáp án giải tích / Yêu cầu | Đo được | Trạng thái |
|---|---|---|---|
| Clean 5 oblique 3D poses (anchor-free PPF+ICP) | `TRE=0.000` mm (`≤0.25`) | `max lTRE=6.37e-14`, `bTRE=2.91e-14` mm | PASS |
| Occlusal gap `1.50 / 0.25 / 0.00` mm (`crown_sdf`) | `+1.500 / +0.250 / 0.000` mm | `+1.50000 / +0.25000 / 0.00000` (`pen=0.0`) | PASS |
| Noisy bilat (0.15 mm) / unilat (0.10 mm) / anchors | `lTRE ≤ 0.40` mm, bit-deterministic | `0.029–0.046` / `0.094–0.228` / `≤0.25` mm | PASS |
| Adversarial (1-arch, scale 0.85–1.15x, mirror, tiny, -4mm, swap) | Fail closed (`passed=False` / `BiteError`) | 100% caught (`det=-1` even under loose cfg; pen `2.71` mm) | PASS |
- Portability & Py3.9: `scripts/check_portability.py ivn/bite.py` -> `OK: 0 portability violations found.`; `scripts/test_py39.py -- -q tests/contracts/test_wp07c_bite.py tests/test_bite_extra.py` -> `63 passed in 202.16s` (Python 3.9.6 + numpy 1.26.4)
- Targeted cmd: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -v tests/contracts/test_wp07c_bite.py tests/test_bite_extra.py` -> `63 passed in 103.74s` (0 failed, 0 xfailed)
- Full pytest: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q` -> `1262 passed in 354.66s (0:05:54)` (0 failed, 0 xfailed)
TIẾP: Carbon kiểm chéo A3-05R.
