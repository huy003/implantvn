# K23_DONE - Mặt trong mão khe biến thiên (nhánh wp/K23)
- Mới: `ivn/crown_bottom.py` (build_crown_bottom, crown_bottom_from_margin, geodesic_from_margin, rational_bias_s, smoothstep_s...). Opt-in; mọi hằng (A,g,L,c,a,T,spacing,cận) là tham số bắt buộc; không sửa mesh_offset/margin_line/file cấm.
- Công thức: khe = A(1-S(f)), f(w) theo trắc địa từ vòng margin K21, mặt = {SDF có dấu = khe} bằng SDF+marching tets của K17. Hai profile: BSR rational-bias (c quan sát -0.28) và DentCraft smoothstep. Bề dày tối thiểu tùy chọn (tổng offset, khác BSR là offset-của-offset).
- Trắc địa = Dijkstra + cập nhật tam giác KS: KHÔNG chính xác (mặt phẳng nguồn điểm 12%, nguồn đường <1%, Dijkstra tới 41% trên lưới 6 láng giềng); xem K23.md.
- Fail closed (có test): mesh hở/đảo chiều, margin ngoài mesh, NaN, khe âm/0, cận lưới >= tỉ lệ khe nhỏ nhất, kết quả không kín/đa tạp/nhiều mảnh, khe đo lại lệch cận, không đơn điệu. Tự đo lại khe bằng khoảng cách chính xác tại ~3x số mặt mẫu.
- Test: `tests/test_crown_bottom.py` 24 test (bảng §1.3, trụ/nón/cầu/mặt phẳng, khe theo chiều cao, tất định).
- Phát hiện: chênh rational vs smoothstep tối đa 0.0364 A (dossier 0.034 A chỉ ở điểm lấy mẫu). Sai số khe có sàn do độ phân giải mesh vào (0.019 mm với cạnh 0.25 mm), không giảm theo spacing.
- Benchmark `scripts/bench_crown_bottom.py`: MÔ PHỎNG công thức, không phải chạy BlueSky; 2.5-15 s cho spacing 0.12-0.05.
- Tài liệu: `docs/knowledge/K23.md`, DECISIONS.md +1 dòng, THIRD_PARTY.md +1 dòng (DentCraft inner.rs gap, chỉ công thức). Synthetic, chưa ca thật.
- Portability: 0 vi phạm; ast (3,9) ok. Full pytest: 2557 passed, 18 skipped, 0 failed (1514.74s).
