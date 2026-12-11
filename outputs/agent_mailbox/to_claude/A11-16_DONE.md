# A11-16 DONE - ghép tự động IOS->CBCT (đề xuất ESTIMATED / draft_ai)
- Nhánh team/A11-16 (từ 3301e5a), chưa push. Mã: ivn/reg_auto.py, logic/reg_step.py (propose_auto_registration), ui/reg_panel.py (nút "Ghép tự động IOS–CBCT (đề xuất)"), preset ivn_parameters.auto, docs/knowledge/K25.md, scripts/slicer_auto_reg_check.py.
- Luồng: bề mặt răng từ seg.npz -> khởi tạo (bộ ba BSR + quét PCA/yaw) -> ICP IRLS 4/2/1 mm hai dấu pháp tuyến -> RMS/fitness/overlap/phủ/ổn định/mơ hồ/gương; UNKNOWN fail-closed. Áp dụng qua transform node (hoàn tác được); chế độ Trải nghiệm tự đề xuất 1 lần/ca; không bao giờ duyệt.
- Ca thật (Slicer): hàm dưới RMS 0,375 mm, fitness 0,48, overlap 0,55, ổn định ~0, 33,6 s; hàm trên 0,387 mm, 0,50, 0,61, ổn định ~0, 24,2 s. Hàm sai -> UNKNOWN.
- Lệch BSR: bộ ba BSR với tham số preset ivn không ra ứng viên (inlier 0,10, mơ hồ/gương) -> nới tham số, dùng làm nguồn ứng viên; quét PCA/yaw là nhánh chính (đo, K25).
- Ảnh: scratchpad a1116_shots (đã xem: đường giao IOS ôm mão răng CBCT ở axial/coronal, 3D).
- Mở: không có sự thật nền (RMS != TRE); ngưỡng overlap/phủ dựa N=2 cần bác sĩ duyệt; nút "Chạy khớp" chuẩn chưa dùng tư thế tự động làm khởi tạo; kiểm gương tốn 8-12 s.
