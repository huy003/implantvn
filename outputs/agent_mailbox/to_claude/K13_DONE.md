# K13_DONE - Kiểm độ ổn định tư thế đăng ký (opt-in)

- Nhánh `wp/K13`. File mới: `ivn/reg_stability.py`, `tests/test_reg_stability.py`, `docs/knowledge/K13.md`; thêm 1 dòng `DECISIONS.md`. `ivn/reg.py` KHÔNG sửa (chỉ import hàm nội bộ); không đụng planner/adapter/sinus.
- API: `check_registration_stability(ios_v, ios_f, tgt_v, tgt_f, T*, config=StabilityConfig(...), points_of_interest_ios=...)` -> `StabilityReport` (stable, reasons, số liệu đầy đủ không làm tròn, từng run).
- Mọi ngưỡng/biên nhiễu bắt buộc (thiếu/NaN/bool -> `StabilityError`); không tính được -> None + lý do (`baseline_not_computable`...), không trả 0.
- Test có đáp án (15): blob bất đối xứng stable (phân tán ~1e-15); mặt tròn xoay -> xoay dư 15 độ, POI lệch 1.31 mm, mơ hồ; hai bản sao cách 9 mm -> tư thế cạnh tranh cách T* 9.0 mm; xác định theo seed; thiếu ngưỡng raise.
- Toàn bộ suite: 1886 passed, 0 failed (11m33s). `check_portability.py` sạch.
- Mức kiểm chứng: synthetic. Giới hạn: chỉ phát hiện trong biên nhiễu/K đã chọn; bắt tư thế cạnh tranh mang tính xác suất; capture ICP 4 mm của reg.py.
- BSR: 0x1402ca560, 0x140b888c0, 0x1409399e0 đánh dấu 'đã phân tích'; không dùng hằng số BSR.
- TIẾP: Lead review wp/K13.
