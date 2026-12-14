# A11-33 · team/A11-33 · Chờ kiểm chéo độc lập
Bước 5 tách khoảng cách thẳng mm, góc và GV một voxel. Hồ sơ GV gồm trục và trung bình bốn điểm ở 60% bán kính tại 11 độ sâu đến chóp. Thiếu mẫu thì từ chối. Không ghi GV vào F06, không gán HU/Misch.
RidgeProbe yêu cầu hai mốc GV cùng ca, SocketAuditConfig và điểm ngoài xương phía thân răng. Truyền vào plan_graft_from_mesh hoặc RidgeLiftPlanSpec. Thiếu tham số thì đường cũ chỉ đo hình học. Thiếu vỏ hoặc nghi ổ nhổ thì RBH quyết định UNKNOWN, giữ số hiển thị ESTIMATED cần bác sĩ duyệt.
load_fsp_catalog yêu cầu nguồn giấy phép, mm, mốc Offset và loại linh kiện. Tách pin, vòng và hai đường kính. Cần cung cấp kind và platform riêng khi chuyển sang CatalogItem. Không kèm dữ liệu hãng.
TRACKER_IDS: BSR-BONE-MEASURE, BSR-SINUS-GRAFT, OSS-SLICER-FSP
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/{K5_sinus_graft_bone_dossier.md,findings/R_C_seg_bone_L3.md,findings/R_I_verification.md}, x/tech/functions.sqlite BlueSkyPlan.exe 0x140ee7d50, 0x140ee9b30, 0x140952d80, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml,catalog/catalog_8_10.bsc (liệt kê)}.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/dentistry/ridge.py:32–132,165–224,384–404, Dental-CBCT-Viewer/src/core/boneQuality.ts:53–99, Slicer-FSP/Modules/GenericImplCreator/{GenericImplCreator.py:375–445,1822–1866,Resources/Libraries/{Mis-7,Sleeved,Sleeveless}.json}.
BSR_VS_OSS: Giữ voxel gần nhất của Bước 5 và thước 3D, thêm vòng DenCT. BSR chưa thấy thuật toán ghép. Dùng tỷ lệ ridge.py trong ROI với audit_extraction_socket, không suy sàn xoang từ GV. A12 dùng lại K24 BSR mặc định, so với bộ lọc max-score bằng compare_catalog_rankings.
GENERALIZATION: Synthetic 3 hướng, lưới dị hướng xoay, đổi gain, thiếu mẫu, FOV, ô hỗn hợp, khóa JSON trùng, sai đơn vị, thiếu mốc, pin khác hệ. Không đổi G1–G3.
| Kiểm tra | Đáp án giải tích | Đo được |
|---|---|---|
| GV = bình phương chuẩn vị trí, D = 4 mm | trung bình vòng trừ trục = 1,44 | 1,44 tại 11 mức × 3 hướng |
| Mốc −100 và 100 | 170 đạt 1,35, 169 dưới ngưỡng | Có vỏ rồi thiếu vỏ, lớp sâu không bù |
| Hốc có vỏ nhưng lõm tâm | 2 mm | 2 mm, cảnh báo ổ nhổ |
| A12 mục tiêu D4 L10, tol 0,2 | BSR 0,125, max-score 0,5 | 0,125 và 0,5, khác lựa chọn |
A12 cục bộ trên 26 cỡ FSP × 9 cặp hệ số D,L ∈ {0,89, 1, 1,11}², tol 0,25 hai chiều. Top 1 trùng 233/234. Ca khác có sai số D,L lần lượt (0,01124, 0,12613) và (0,12360, 0,09910). Trung vị 5 lượt BSR 73,23 ms, max-score 14,56 ms, khác phạm vi lọc.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 PASS real_lower và real_upper ở pose xem thử và mào xương từ mask. Slicer 5.8.1 Qt/MRML Bước 7→5 PASS GV một điểm, trục và vòng. scripts/slicer_e2e_real_chain.py PASS cả hai ca, STL/PDF nháp.
Kiểm thêm 4→7→5 sau kéo pose đến mào xương, thước khớp chiều dài đến 0,001 mm. Thoát tức thì từng gặp QTimer gọi QPushButton đã hủy ở main_shell.py:882. Chờ Qt xử lý sự kiện xong thì PASS cả hai, không sửa shell.
PYTHONPATH=$PWD:$PWD/slicer/ImplantVN với .venv chung, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-33/ivn/__init__.py
python -m pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3328 passed, 41 skipped, 3 xfailed, 44 warnings in 632.06s. Khởi chạy trước khi thêm tệp test A11-33 và hoàn tất các kiểm tra đầu vào.
pytest -q nhóm bắt buộc trên mã cuối 278 passed in 32.87s. Contract WP11b, bone_audit, audit A11-21/22 và 27/28, real_chain_e2e 68 passed, 3 xfailed (G1–G3 đã có, ngoài phạm vi).
python scripts/check_portability.py OK, 0 lỗi. python scripts/check_wp_gate.py --wp A11-33 --base main OK.
Chỉ kiểm kỹ thuật macOS. Chưa kiểm máy trạm Windows hoặc nghiệm thu lâm sàng.
