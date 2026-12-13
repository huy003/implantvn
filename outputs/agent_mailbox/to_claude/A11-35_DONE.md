# A11-35 · team/A11-35 từ team/AUDIT-33 (6759dc7) · Chờ kiểm chéo độc lập
M1 · Bước 3 hiện lift.note. Điểm khảo sát lùi dọc trục về thân răng, tách khỏi platform đo RBH, độ nhô và hình học nâng. Kiểm tra toàn vùng khảo sát trong ROI. Cờ ổ nhổ giữ RBH quyết định UNKNOWN.
Mốc GV khí, xương xốp do người dùng nhập cho cùng ca, xóa khi đổi ảnh. Cấu hình SocketAuditConfig trong sinus_bsr_observed.json lấy từ phantom A11-33 (ivn_synthetic_check). Bỏ trống cả ba ô vẫn mô phỏng và cảnh báo chưa khảo sát. Nhập dở hoặc sai thì từ chối mô phỏng.
FSP · Chọn sửa ported_to theo phạm vi API và test. Chưa tích hợp FSP vào planner hoặc UI. Không kèm dữ liệu hãng.
M2 · Từ chối mô phỏng khi mặt nạ xoang chạm bất kỳ mặt nào của ảnh vì trường nhìn có thể cắt xoang. Thông báo tiếng Việt, không trả thể tích giả.
M3 · Số nguyên JSON vượt miền float bị từ chối bằng CatalogError cho cả FSP và catalog thường. Gỡ xfail M1–M3, giữ nguyên các kiểm tra độc lập.
TRACKER_IDS: BSR-SINUS-GRAFT, OSS-SLICER-FSP
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/{K5_sinus_graft_bone_dossier.md,findings/R_I_ai_placement_L3.md}, x/tech/functions.sqlite BlueSkyPlan.exe!0x140952d80 và tên hàm sinus/graft, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml}, liệt kê catalog/implants.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/dentistry/ridge.py:17–20,92–138,175–197,385–404 và Slicer-FSP/Modules/GenericImplCreator/GenericImplCreator.py:348–383.
BSR_VS_OSS: K5 không tìm thấy thuật toán xoang tương ứng. Giữ K11h, nguyên tắc loại nhãn cắt FOV của ridge.py và schema FSP. Giữ nguyên xếp hạng A12 của BSR.
GENERALIZATION: Phantom ngoài xương, trong xương, lệch trục, sát biên ROI, khí nối đến mặt cuối ảnh, lưới xiên 8 seed, số nguyên 400 chữ số. Không đổi G1–G3.
| Thử nghiệm | Đáp án giải tích | Đo được |
|---|---|---|
| Platform z = 1,5 mm, lùi 3 mm dọc +Z | z khảo sát = −1,5 mm | −1,5 mm, độ nhô và thể tích không đổi |
| Bản xương từ −0,25 tới 5,25 mm | 5,50 mm | 5,50 mm ESTIMATED, UNKNOWN |
| Phantom Qt/MRML, vòm R = 1,5 mm và H = 1 mm | πR²H/2 ≈ 3,534 mm³ | 3,514 mm³ trước và sau khảo sát, cảnh báo đổi từ chưa khảo sát sang nghi thiếu vỏ |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 real_lower và real_upper PASS RidgeProbe tại mào từ mask, lùi 2 mm, 49 cột mỗi ca. Mốc thử p1 GV trên lưới thưa và trung vị mask, không phải chuẩn lâm sàng.
Slicer 5.8.1 scripts/slicer_e2e_real_chain.py PASS real_lower (STL 14132 mặt, PDF 23891 byte), real_upper (17892 mặt, 23660 byte), đều nháp.
Probe Qt/MRML tạm Bước 7 → 3 PASS cả hai ca. Kiểm tra nhập thiếu/đủ, xóa GV khi đổi ca, mất hiệu lực khi sửa mốc. Hạt khí thử gần tâm ảnh cho UNKNOWN và không có thể tích trên cả hai, chưa chứng minh nâng xoang thành công trên ca mẫu.
PYTHONPATH=$PWD:$PWD/slicer/ImplantVN với .venv chung và PythonSlicer, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-35/ivn/__init__.py
pytest -q nhóm 7 tệp yêu cầu → 202 passed in 33.58s, 0 xfail. python3 scripts/check_portability.py và kiểm riêng hai tệp Slicer → 0 vi phạm.
python -m pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3394 passed, 41 skipped, 3 xfailed (G1–G3), 44 warnings in 730.77s. Test UI bổ sung về thông khí tới biên ảnh thêm sau lúc thu thập toàn bộ, đã đạt trong nhóm 202.
python3 scripts/check_wp_gate.py --wp A11-35 --base team/AUDIT-33 → OK.
Chỉ kiểm kỹ thuật macOS. Chưa kiểm Windows, chưa nghiệm thu lâm sàng.
