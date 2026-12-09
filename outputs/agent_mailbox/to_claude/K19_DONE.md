# K19_DONE - đối chiếu AREG_IOSCBCT / FlexReg / DenCT với registration ImplantVN
Nhánh `wp/K19`. Chi tiết, nguồn `repo@commit:file:line`, BSR, lợi ích: `docs/knowledge/K19.md` (bảng 15 kỹ thuật).
- GIỮ (đã có, hầu hết chặt hơn AREG): ICP point-to-plane hai dấu pháp tuyến + MIN_NORMAL_AGREEMENT 0.5 (`reg.py:132,1317`), half-max iso (`reg.py:752`), crop 25 mm, settle 1e-3, spread/drift/fitness là cổng fail-closed (AREG chỉ log), LOO landmark.
- TRIỂN KHAI opt-in: `ivn/reg_crown.py` (`register_ios_to_cbct_crowns`): ICP chỉ đỉnh thân răng (ý tưởng AREG `_crown_points`, code tự viết). `min_crown_share` + mặt nạ bool bắt buộc; thiếu/sai raise; share thấp -> quay về mặc định.
- Benchmark `scripts/bench_k19_reg.py` (6 seed): lợi lệch 1.0 mm: mặc định TRE 0.52-0.71 mm, 0/6 qua cổng; thân-răng TRE 0.011 mm, 6/6. Lợi 0.5 mm: TRE 0.32 -> 0.009 mm. Mặt nạ đảo (chỉ lợi): fail closed 0/6. Nửa cung: không false-pass.
- KHÔNG làm: `landmarks_on_enamel` (`scripts/bench_k19_enamel.py`, 60 ca khớp cắn đóng: đúng 45 vs 44, hại ở k=3 do <4 cặp; 0 false-pass cả hai); FlexReg patch (IOS-IOS theo thời gian, khác bài toán, hoãn); DenCT ICP cắt tỉa (thử mô phỏng: không ổn định, TRE xấu hơn ở lợi 0.5 mm).
- `ivn/reg.py` KHÔNG sửa; mặt nạ toàn True cho transform bit-identical + cùng GateReport (test). THIRD_PARTY.md thêm 2 dòng (AREG BSD-style, DenCT MIT; không chép mã).
- Test: tests/test_reg_crown.py (13 pass); toàn suite: 2034 passed, 0 failed (13m42s, sau sửa K19R); check_portability 0 vi phạm.
- Lead quyết 10/12 (đã cài): ngưỡng riêng thân răng (fitness, rms) bắt buộc, thiếu -> raise; GateReport báo cả số đo thân răng và toàn cung (không gate toàn cung); provenance ghi `registration_mode`; spread/drift/chirality/LOO giữ; chỉ bật khi caller gọi.
- Việc chờ Lead: (2) nguồn nhãn thân răng (segmentation) chưa có; (3) chỉ 1 phantom, lợi nhân tạo, chưa có ca thật; #11/#13 chưa bác bỏ trên dữ liệu thật.
- Sửa theo audit K19R: F1 ngưỡng thân răng không lỏng hơn config (+ghi applied_*; mặt nạ toàn True = full_arch_equivalent), F2 NaN/Inf mọi đỉnh raise, F3 wholearch_error chỉ bắt lỗi dự kiến, F4 giới hạn mặt nạ nửa cung ghi K19.md.
