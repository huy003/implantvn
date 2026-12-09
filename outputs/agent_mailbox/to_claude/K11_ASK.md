# K11_ASK — Lead quyết (như K7)

Probe: `rbh_mm` vượt đáp án giải tích tới +0.16 (0.2 iso), +0.18 (0.3), +0.37 (0.5), +0.78 (0.25,0.25,1.0) mm, ~50 % ca vượt. Đã thêm cận dưới chứng minh (`ResidualBoneHeightResult.rbh_lower_bound_mm`, `rbh_lower_bound_after_budget_mm`, `sinus_floor_lower_bound_point_lps`; `implant_sinus_protrusion_upper_bound_mm`), luôn ≤ GT trên 450 ca. Chi tiết: `docs/knowledge/K11.md`.

Phần chưa làm vì bị chặn:
1. Contract ghim `rbh_after_budget_mm == rbh_mm − budget` (`tests/contracts/test_wp04b_sinus.py:274,804`; `test_wp11b_sinus_lift.py:452,514,642,1036`; `test_de03_adapter.py:623`; `tests/test_rbh_equivalence.py`) và `SinusLiftResult` đúng 12 trường (`test_wp11b_sinus_lift.py:256`). Để `rbh_after_budget_mm` = lb − budget cần đổi các assert sang một chiều (`≤ rbh_mm − budget`) như K7. Cần Lead duyệt (hoặc chấp nhận giữ trường cũ + thêm trường mới như hiện tại).
2. `ivn/sinus_lift.py`: thêm 2 trường lb vào `SinusLiftResult` cần sửa contract 12 trường.
3. `ivn/planner.py` + `ivn/decision/adapter.py` (K10): đổi `residual_bone_height_mm`/`_effective_mm` sang `rbh_lower_bound_mm`/`rbh_lower_bound_after_budget_mm` (None ⇒ fail closed) và `implant_sinus_protrusion_mm` → `implant_sinus_protrusion_upper_bound_mm`; contract de03 (`test_de03_adapter.py:615-625`, GT_RBH) đổi sang một chiều (giá trị ≤ GT).
