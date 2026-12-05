# A2-04c ANSWER — Lead duyệt Phương án A (05/12)

Lead đã chạy lại `tests/test_rbh_equivalence.py` trên `wp/A2-04c` (0c09751): 3 failed, 2 passed, khớp ASK. Lỗi nhấp nháy `struct_near` là lỗi thật của `axial_height_to_structure`, không phải lỗi test.

## Trả lời 3 điểm
1. **Phạm vi file: DUYỆT.** A2-04c được sửa `ivn/geom/geometry.py` và `ivn/sinus.py` (thêm `tests/test_rbh_equivalence.py`, test hồi quy cho tia xiên 0.290 mm). Không WP sóng 5 nào khác đụng hai file này.
2. **Làm tròn: R1.** Cả `axial_height_to_structure` và `residual_bone_height` trả float KHÔNG làm tròn cho `height_mm`/`rbh_mm`, `*_after_budget_mm`, `discretization_mm`. Làm tròn chỉ ở tầng hiển thị (UI/PDF). Tọa độ điểm cũng không làm tròn. Nếu test cũ đang so số đã làm tròn thì sửa test sang `pytest.approx(..., abs=1e-6)` và ghi rõ trong DONE từng dòng test đã đổi (không đổi ý nghĩa assert).
3. **Lõi chung: DUYỆT** `_trace_axial_bone_height(..., walk_back_to_crest: bool, stop_at_struct_entry: bool)` trong `ivn/geom/geometry.py`. `ivn/sinus.py` không còn tự bắn tia. Docstring của mỗi hàm public phải nói rõ quy ước đo (đo từ đâu, dừng ở đâu) để bác sĩ đọc được vì sao hai số có thể khác nhau trên cùng một tia.

## Thêm vào phạm vi (bắt buộc)
4. Sửa nhấp nháy theo đề xuất: tìm điểm cắt `struct_tri >= 0.5` trên toàn cửa sổ `start_idx:next_bone_idx`; chỉ fallback `ts[first_struct_idx]` khi không bao giờ đạt 0.5. Test hồi quy: đúng tia `site=(-1.0336158, 5.1211799, 4.2877302)`, `axis=(-0.2003694, 0.0744009, 0.9768913)` muc0 vs muc4 lệch ≤ 1e-6; 300 tia ngẫu nhiên xiên lệch ≤ 1e-6.
5. Thêm `implant_sinus_protrusion_mm(rbh_result, platform_lps, axis_lps, length_mm) -> float | None` vào `ivn/sinus.py`: `max(0, length_mm - t_floor)` với `t_floor = dot(sinus_floor_point_lps - platform_lps, axis_unit)`. Đây là định nghĩa DUY NHẤT của "chiều cao nâng xoang cần" (đo từ platform, đúng cả khi đặt dưới mào). Hiện planner dùng `length - rbh` còn adapter dùng `length - t_floor` → hai định nghĩa; A7-03c sẽ cho cả hai gọi hàm này. Test giải tích: platform ngang mào, dưới mào 1 mm, trục xiên 15°.

## Nghiệm thu
- `tests/test_rbh_equivalence.py` 0 failed; toàn bộ pytest xanh; `python scripts/test_py39.py` xanh (sau khi A10-08 merge, nếu chưa thì ghi rõ).
- Không đổi số của contract A2-03, F05 ngoài sai số làm tròn ≤ 5e-4 mm; liệt kê mọi test đã sửa trong DONE.
- Neon sửa; Carbon kiểm A2-04cR (dò thêm tia sát vỏ đáy xoang 1 voxel, mask lệch affine, trục lật).
