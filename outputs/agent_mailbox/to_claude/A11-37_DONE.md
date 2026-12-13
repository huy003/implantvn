# A11-37 · team/A11-37 từ team/AUDIT-35 (c36ea46) · Chờ kiểm chéo độc lập
B1 · Trước khi nâng, lan khí 6 hướng theo ngưỡng của phân đoạn. Nới hộp qua từng mặt có khí liên thông tới khi kín hoặc chạm biên ảnh gốc. Giữ nguyên ROI xem trước. API nhận mask độc lập vẫn kiểm đủ 6 mặt mask.
B2 · Độ sâu có dấu so với platform = trung vị độ sâu ngoại vi trừ khoảng lùi. So với hình chiếu mào RBH trên trục. Lệch quá bán kính đầu dò + một bước mẫu thì hiện độ sâu, trả UNKNOWN và từ chối nâng.
Giới hạn 2,5 mm theo preset phantom (2 + 0,5), dành cho chênh tâm–vành và lấy mẫu rời rạc. Đây là giả định kỹ thuật cần kiểm chứng, chưa có ngưỡng lâm sàng.
B3 · Ngưỡng vỏ ≤ ngưỡng xương của ROI thì hiện “Không đánh giá được vỏ mào”, giữ kiểm tra lõm tâm và RBH quyết định UNKNOWN.
B4 · Lỗi hình học sau khảo sát mang theo ghi chú để UI giữ cảnh báo. Gỡ đúng 4 xfail B1–B4, giữ G1–G3 và K11h.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K5_sinus_graft_bone_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x140ee9b30, 0x140c7cba0, 0x140cff2a0 và tìm tên sinus/graft, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{wizard,CNNRuntime_models_models}.xml, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml}.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/dentistry/ridge.py:195–224,386–401 và worker/cc_filter.py (ndimage.label). Rà từ khóa sinus lift, crest_z, cortical_ratio, bone graft trên kho .py/.ts/.rs.
BSR_VS_OSS: H03 và K5 chưa xác minh thuật toán xoang tương ứng. Giữ tỷ lệ 1,35 và cảnh báo nhãn bị cắt theo ridge.py. Theo thành phần khí đã chọn bằng SciPy, tránh gán nhãn nguyên ảnh và tránh lấy nhầm khoang lớn nhất.
CXM_EXHAUSTED: functions.sqlite BlueSkyPlan.exe không có sinus/graft/antrum trong 5613 RTTI hay FTS pseudocode. x/tools/output có mô hình airways. Đọc 2702 dòng wizard.xml và models.xml từ 01_Original_Archive-004.7z không thấy sinus/graft/crest. OSS ridge.py:387–400 tránh nhãn bị cắt, không cho dung sai B2.
GENERALIZATION: 400 thể tích ngẫu nhiên seed 1137 khớp ndimage.label toàn ảnh (202 kín, 198 chạm biên). 12 tổ hợp GV 100/400/950 × có/không ổ × nâng 1/50 mm đạt. Test biên ROI và 8 seed lưới xiên vẫn đạt.
| Phantom | Đáp án giải tích | Đo được |
|---|---|---|
| Hầm khí qua ROI, từng hướng ±x/y/z | Thông thì từ chối, đứt trước biên thì chạy | 6/6 cặp đúng, preview không đổi |
| Platform z=1,5 mm, bản đối z=−5 mm | −6,50 mm, từ chối | −6,50 mm, UNKNOWN |
| GV xốp 400, bản 950, lõm tâm 1,5 mm hoặc phẳng | Chỉ cảnh báo ổ khi lõm | Đúng cả khi nâng lỗi ở 50 mm |
| Khí −750, xốp 250, ngưỡng vỏ 600 | Đánh giá được tại 599, từ chối đánh giá vỏ tại 600/650 | 3/3 đúng |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 real_lower và real_upper PASS RidgeProbe 49 cột/ca, platform thử tại mào mask, lùi 2 mm, mốc khí p1, GV xốp 100/400 kiểm cảnh báo ngưỡng vỏ.
Slicer 5.8.1 scripts/slicer_e2e_real_chain.py PASS real_lower (STL 14132 mặt, PDF 23888 byte) và real_upper (STL 17892 mặt, PDF 23659 byte). Tất cả là bản nháp.
Probe Qt/MRML tạm 4 → 7 → 3 PASS. Pose kéo và hạt khí thử cho UNKNOWN, real_lower thiếu đáy xoang, real_upper hiện chạm biên. Chưa chứng minh nâng thành công trên ca mẫu. Lần đầu timer main_shell gọi nút đã hủy khi thoát, chạy lại xử lý sự kiện Qt và thoát module sạch.
PYTHONPATH=$PWD:$PWD/slicer/ImplantVN · .venv chung và PythonSlicer import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-37/ivn/__init__.py
pytest -q nhóm mở rộng 12 tệp gồm hai audit → 317 passed in 43.92s. python scripts/check_portability.py và kiểm riêng hai tệp Slicer → 0 vi phạm.
python -m pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3456 passed, 41 skipped, 3 xfailed (G1–G3), 44 warnings in 534.85s.
python scripts/check_wp_gate.py --wp A11-37 --base team/AUDIT-35 → OK.
Chỉ kiểm kỹ thuật trên macOS. Chưa kiểm Windows, chưa nghiệm thu lâm sàng.
