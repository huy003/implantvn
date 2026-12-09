# K20R_DONE - độc lập audit wp/K20 (fdi_assign)
VERDICT: PASS_WITH_NOTES (không có lỗi chặn; không sửa code)
- Phải/trái ĐÚNG: s<mid = phải = Q1/Q4, khớp pano.py (s tăng Phải->Trái; trong LPS +x = trái nên x<mid cũng = phải). Probe cung LPS 4 góc đủ 32 răng: 32/32 đúng; lật x -> Q1<->Q2 (đúng, caller phải cấp s theo quy ước pano). Mức: OK.
- DP: so vét cạn 60 cung ngẫu nhiên (n<=6, 9^n nhãn, cùng mô hình chi phí): 0 lệch; đơn điệu ngặt, mất răng/thừa/mơ hồ chạy đúng.
- M1 (Medium) false-confident với dữ liệu SẠCH hình học thuần khi cung nằm ngoài scale_grid: cung co 0.8x, mất 30%, jitter 0.7mm -> 9.75% sai/ 14.7% abstain; jitter 1.0mm -> 2.2% sai; mất 50% -> 2.6% sai. Min-marginal không bắt được vì mô hình sai chung. Khuyến nghị: ghi rõ giới hạn "scale_grid phải phủ cung thật"; cân nhắc cờ khi scale tối ưu chạm biên lưới.
- L1 class_probs không chuẩn hóa vẫn được nhận (x100 -> ok; chỉ check hữu hạn, >=0); L2 class_probs phi số -> ValueError (không phải FdiAssignError); scale_grid vô hướng -> TypeError. NaN/inf/rỗng/jaw/config sai: fail closed đúng.
- Bản quyền: không chép ToothSeg (cấu trúc khác hẳn: 33 lớp/16 slot, scipy, nibabel); THIRD_PARTY ghi Apache-2.0 b29d101 đúng; ToothSeg không có NOTICE -> đúng.
- Benchmark: trung thực về cờ, nhưng sinh dữ liệu cùng mô hình (tâm=cộng dồn bề rộng, mẫu Wheeler) với tham số tự đặt; xác suất luôn dành 0.15 cho nhãn thật (hào phóng); abstain không tính sai (có công bố); pano_geom bỏ cờ bất thường. So sánh hợp lệ cho synthetic, không suy ra ca thật.
- Phạm vi file: chỉ 7 file mới/sửa nhỏ, pano/seg không đổi. Chạy: test_fdi_assign 10 pass, test_pano_extra 8 pass, seg_post+seg_runner 40 pass, check_portability 0 vi phạm.
Repro: /private/tmp/claude-501/s/165320201330/scratchpad/k20_audit/p1.py p2.py p3.py (python venv của implantvn).
