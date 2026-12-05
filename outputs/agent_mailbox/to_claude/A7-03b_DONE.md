# A7-03b DONE — Implement `ivn/decision/adapter.py` (Contract `I019` / `DE-03`)
- Branch: `wp/A7-03b` | Model: `Neon / inherit` | Mức kiểm chứng: **synthetic/unit** (chưa chạy Windows/ca thật).
- Files: `ivn/decision/adapter.py` (implement), `tests/test_adapter_extra.py` (mới, 7 test), `tests/contracts/test_de03_adapter.py` (gỡ `@_XFAIL_A7_03B` + dọn 1 khối stub cũ `pytest.raises(NotImplementedError)` dòng 337–345 thành assert `Candidate`/`id=="C0"`, giữ nguyên 2 assert `TypeError` và toàn bộ logic contract), `outputs/agent_mailbox/to_claude/A7-03b_DONE.md`.
- Single-source-of-truth: ủy thác trực tiếp `clearance_to_structure`, `width_profile`/`width_deficit`, `planned_augmentation`, `ivn.sinus.residual_bone_height`, `angle_deg`, `math.dist`, `ivn.cost.load_price_catalog` + hằng `GRAFT_ITEM_KEY`/`GRAFT_UNIT_CM3`/`SUPPORTED_CURRENCY` + `Decimal(ROUND_CEILING)` (0 `approved=True`, 0 ngưỡng mặc định, 0 `* -1`).
- Fail-closed: lỗi cấu trúc -> `AdapterError`, bảng giá hết hạn/hỏng -> `CostError`; mask thiếu/rỗng/lệch affine/ndarray trần/ngoài FOV/trục ngoài xương/thiếu `target_bone`/thiếu item -> `None`; va chạm/`interior_overlap` -> `clearance=0.0`, `effective=-budget`, `collision=True`.
- Equivalence & contract: khớp `ivn.planner` `<= 1e-6` (exact `None`/`bool`/`int`) trên 96 ứng viên R46 + 64 ứng viên R16 (gồm mucosa 4 mm, `sinus_lift_mm` theo `sinus_floor_point_lps` cả dưới mào, GBR/ROI, pose lệch+nghiêng, lật trục LPS, `decide()` Pareto).
- Portability & Py3.9: `scripts/check_portability.py ivn/decision/adapter.py` -> `OK: 0 portability violations found.`; Py3.9 AST clean (`from __future__ import annotations`, không `slots`/`kw_only`).
- Cmd adapter: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A7-03b && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q tests/contracts/test_de03_adapter.py tests/test_adapter_extra.py`
- Output adapter: `18 passed in 19.75s` (0 xfailed, 0 failed).
- Cmd full: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A7-03b && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Output pytest dòng cuối: `1154 passed, 16 xfailed in 341.21s (0:05:41)` (chỉ còn 16 xfail của `test_wp11b_sinus_lift.py`).
TIẾP: Carbon kiểm chéo I019bR.
