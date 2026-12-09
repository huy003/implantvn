# K4 DONE - multi-implant pair safety (Sonnet)
File: ivn/multi_implant.py, tests/test_multi_implant.py, docs/knowledge/K4.md (nhánh wp/K4; không đụng planner/adapter).
Kiểm: `python -m pytest -q tests/test_multi_implant.py` -> `28 passed` (sau vòng sửa K4R); check_portability OK (0 violations); ast.parse feature_version=(3,9) OK.
Đáp án giải tích (đo vs đúng): trụ song song 6.0 vs 6; đồng trục 5.0 vs 5; trụ chéo vuông góc 2.000000000000061 vs 2; nón cụt song song 14.0 vs 14; nón taper ngược 16/sqrt(1.04) khớp 1e-9; chạm đúng 0 + overlap; độ xuyên 1.0000000138 vs 1 và 2.0 vs 2; góc 90/180/45/1e-9rad chính xác.
Brute-force 240 cặp (seed 20260101): GJK <= brute mọi cặp, sai số max 8.4e-3 mm; 9 cặp sát biên báo riêng (0 overlap sai). Quét biên chạm 15000 lần: 0 raise.
K4R fix: F1 GJK không raise, trả cận dưới `exactness=conservative_lower_bound`; F2 CONTACT_TOL_MM=1e-6; F3 độ xuyên giải tích hai trụ song trục; F4 miền số học size (1e-3,1e3] mm, |tọa độ|<=1e5, từ chối bool/str, chuẩn hóa max-abs; F5 báo cặp sát biên.
Benchmark: 8 implant / 28 cặp = ~10 ms; cặp chồng lấn (EPA) ~110 ms/cặp.
BSR: 0x1405eb930 chỉ là bộ định dạng thông báo (cờ bit distance/angle độc lập); công thức/ngưỡng BSR không đọc được -> thiết kế từ GJK (1988). Ngưỡng là tham số bắt buộc.
Mức kiểm chứng: SYNTHETIC (Mac). Chưa Windows/Slicer/ca thật.
Lưu ý: góc có hướng (platform->apex), 2 hàm đối diện = 180° -> nhóm theo hàm hoặc undirected_axes=True.
TIẾP: WP tích hợp vào PlannerInput/decision adapter (metric implant-implant, reason_codes), nhận ngưỡng từ config duyệt; thêm abutment/mão nếu cần.
