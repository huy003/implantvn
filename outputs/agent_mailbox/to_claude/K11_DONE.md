# K11_DONE
- Probe: `rbh_mm` vượt GT giải tích tới +0.16 (0.2 iso), +0.18 (0.3), +0.37 (0.5), +0.78 mm (0.25,0.25,1.0); ~50 % ca vượt.
- Thêm cận dưới chứng minh (`ivn/sinus.py`): `rbh_lower_bound_mm`, `rbh_lower_bound_after_budget_mm`, `sinus_floor_lower_bound_point_lps` (None = không chứng nhận ⇒ fail closed), `implant_sinus_protrusion_upper_bound_mm` (K11R F1/F2: đo trên hình trụ implant, chữ ký mới `(bone_mask, vol, *, platform_lps, axis_lps, length_mm, radius_mm)`). Luôn ≤ GT trên 450 ca probe; thiếu hụt ≤ ~2 bước theo tia.
- Giữ nguyên `rbh_mm`, `rbh_after_budget_mm` (contract ghim `= rbh_mm − budget`) và `SinusLiftResult` (contract ghim 12 trường).
- Giả thiết chứng minh: ô voxel đủ 8 tâm xương nằm trọn trong xương thật (xem K11.md).
- Test: `tests/test_k11_rbh_lower_bound.py` (14). Toàn bộ: 1912 passed, 0 failed. Portability OK.
- BLOCKED / chờ Lead: `K11_ASK.md` (đổi assert contract sang một chiều; nối sinus_lift; planner/adapter thuộc K10).
- Docs: `docs/knowledge/K11.md`; DECISIONS.md đã thêm 1 dòng.
