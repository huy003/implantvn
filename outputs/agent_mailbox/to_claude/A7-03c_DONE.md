# A7-03c DONE — Thống nhất nguồn sự thật nâng xoang, graft_units & discretization_uncertainty_mm
- File sửa: ivn/cost.py (+graft_units & __all__, price_option ủy thác), ivn/planner.py (gọi implant_sinus_protrusion_mm + graft_units, bỏ length-rbh / ROUND_CEILING / 0.5*max(spacing)), ivn/decision/adapter.py (gọi implant_sinus_protrusion_mm + graft_units, discretization lấy từ clearance_to_structure/residual_bone_height -> None fail-closed khi chỉ đo phi-voxel), tests/test_cost_extra.py, tests/test_planner.py, tests/test_planner_equivalence.py, tests/test_adapter_extra.py (0 sửa tests/contracts/ & E2E).
- Lệnh kiểm 1: PYTHONPATH=. .venv/bin/python -m pytest -q tests/contracts/test_de03_adapter.py tests/contracts/test_wp13_cost.py tests/test_adapter_extra.py tests/test_cost_extra.py tests/test_planner.py tests/test_planner_equivalence.py tests/e2e/test_e2e_r46_r16.py -> 71 passed in 68.60s.
- Lệnh kiểm 2 (full venv): PYTHONPATH=. .venv/bin/python -m pytest -q -> 1241 passed, 58 xfailed in 566.50s (0 failed, 0 error).
- Lệnh kiểm 3 (Py3.9.6 + numpy 1.26.4 + pydicom 2.4.4): PYTHONPATH=. .venv/bin/python scripts/test_py39.py -> 1306 passed, 58 xfailed, 14 warnings in 1123.91s (0 failed, 0 error).
- Portability & AST Py3.9: scripts/check_portability.py ivn/planner.py ivn/decision/adapter.py ivn/cost.py -> OK: 0 portability violations found; AST 3.9 sạch; grep 0 ROUND_CEILING / 0 GRAFT_UNIT_CM3 / 0 0.5*max(spacing) trong planner.py & adapter.py.
| Ca kiểm chứng (CBCT_LPS) | Đáp án giải tích | Đo được (planner / adapter) | Sai lệch / ghi chú |
|---|---|---|---|
| R16 0° (muc 4mm, L=10): mào -> dưới mào 1.0 mm | delta = +1.000000 mm | 5.100000 -> 6.100000 / 5.100000 -> 6.100000 | \|p-a\|=0.0, delta=+1.000000000 |
| R16 15° xiên (muc 4mm, L=10): mào -> dưới mào 1.0 mm | delta = +1.000000 mm | 4.914914 -> 5.914914 / 4.914914 -> 5.914914 | \|p-a\|=0.0, delta=+1.000000000 |
| graft_units(cm3): 0 / 1e-9 / 0.5 / 0.500001 / 1.0 / 1.5 | 0 / 1 / 1 / 2 / 2 / 3 | 0 / 1 / 1 / 2 / 2 / 3 (khớp price_option & adapter) | None/bool/np.bool_/NaN/Inf/<0 -> CostError |
| discretization_uncertainty_mm (clearance / RBH / phi-voxel) | 0.2 / 0.2 / None | 0.2 / 0.2 / None (fail-closed) | Không còn 0.5*max(spacing) cục bộ |
- Mức kiểm chứng: synthetic/unit + real Py3.9 on Mac (chưa chạy Windows/ca thật) | Model: Neon / inherit.
TIẾP: Carbon kiểm A7-03cR.
