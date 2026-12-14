# V2-19 · team/V2-19 từ b3a5f13
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_F_bsp_guide_body_L3.md và x/tech/functions.sqlite, BlueSkyPlan.exe!140b0f150 → 140b0ff80, 140bbeb50 (hug), 140783ea0 (DICOM).
Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml, clearLabelTool và clearStrokes của CGuideWidget.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-mesh/src/decimate.rs, Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py, SlicerAutomatedDentalTools/ALI/ALI.py và ToothSeg/toothseg/baselines/baselines/models/cluster.py.
BSR_VS_OSS: Giữ thứ tự giảm mặt rồi làm khít của BSR và kiểm tỷ lệ yêu cầu riêng với tỷ lệ đạt như cách DentCraft ưu tiên sai số. 0,975 và khe + 0,005 mm là thông số thử V2-08. Không đổi CAD hay G1–G3.
Kiểm gói trước khi công bố. Đối chiếu bundle bằng tham chiếu, tắt chế độ đặt điểm trước khi xem trước hoặc xuất gói. Chấp nhận đúng hai nhãn nạp ca của main_shell.
python-real lọc thành phần PYTHONPATH rỗng, xả stderr từng khối 4 KiB, giữ 64 byte nối khối. Chỉ báo mã thoát và nhóm lỗi cố định, không đưa stderr vào thông báo. Giữ LANG và LC_ALL của bên gọi, đặt PYTHONUTF8=1 riêng cho tiến trình con.
GENERALIZATION: Bốn tổ hợp tùy chọn, ba offset, sai kiểu, NaN/Inf, nạp lại cùng ID, giả lập trùng địa chỉ. Tiến trình Python thật ghi hơn 1 MiB stderr có tên tệp giả và byte lỗi, thoát 23. Phân loại OOM, thiếu thư viện và lỗi khác, không lộ tên tệp.
| Phép thử | Kỳ vọng | Kết quả |
|---|---|---|
| Offset 0 / 0,2 / 0,4 mm | Reach 0,005 / 0,205 / 0,405 mm | Chấp nhận sai số 10⁻¹² mm, chặn lệch 10⁻⁶ mm tại 0,2 mm |
| Tỷ lệ yêu cầu | 0,975 | Nhận số 0,975, chặn 0,95 và chuỗi |
PYTHONPATH=$PWD với .venv chung và PythonSlicer 3.9.10 đều import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-19/ivn/__init__.py.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q -n 2 --dist loadfile trên 7 tệp chỉ định → 84 passed in 38.11s. Toàn bộ slicer/ImplantVN/tests và 9 tệp liên quan → 533 passed, 4 skipped, 1 xfailed, 4 warnings.
Lượt toàn bộ tests và slicer/ImplantVN/tests trước sửa preview → 5916 passed, 46 skipped, 3 xfailed, 2 failed tại test_audit_a1121_22::test_preview_cleanup_and_no_promotion (upper, audit).
Sửa lỗi có sẵn ở b3a5f13 làm mất bản xem thử chỉ có hình. Khi bật giảm mặt hoặc làm khít vẫn chặn thiếu metadata. Sau sửa, --lf → 2 passed và 4 tệp audit/UI → 75 passed. Chưa lặp toàn bộ.
AST so với b3a5f13 sau chuẩn hóa nhãn, giữ nguyên cả 99 assert/raise/need (session 42, implant_edit 42, real_sample 15). Probe đường dẫn âm tính sinh cùng chuỗi byte.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, IMPLANTVN_DEMO_BUNDLE_DIR, Slicer 5.8.1 Qt/MRML trên macOS. real_lower và real_upper PASS real_sample và l5_widgets (xem trước 0,38 mm, xuất 0,23 mm, chặn đầu vào sai).
Slicer test_v2_14_guide_ui_options.py PASS cả hai khi bật giảm mặt + làm khít với mốc mô phỏng trên IOS. STL 41.176 / 54.256 mặt, mỗi máng một thành phần, 0 tự giao. Đổi tùy chọn xóa kết quả cũ, giữ viền sửa tay.
PythonSlicer nạp lại hai bundle và kiểm gói V2-14, xác nhận tỷ lệ 0,975, tầm kéo 0,205 mm. Cả hai chặn khi tăng tầm kéo 10⁻⁶ mm trong bộ nhớ.
Slicer test_v2_15_clinic_import.py PASS DICOM + PLY tổng hợp, thiếu mô hình khóa các bước sau, hủy và chuyển real_lower với MRML và lịch sử mới.
Chairside PASS cả hai hàm, 4 bước 6 lần nhấp, 9 bước 7 lần nhấp, audit chặn S2 khi S1 chưa duyệt, đóng cảnh PASS. Cả 5 script bắt buộc và 2 test Qt đều exit 0, 0 traceback. Có thông báo IMK macOS ở chairside và V2-15.
Phantom r46 PASS slicer_session_check.py và slicer_implant_edit_check.py. Mở lại lệch tâm 0,000 mm, dịch 2 mm về phía ống làm giảm khoảng hở đúng 2 mm và chặn duyệt.
check_windows_readiness.py trên 215 tệp từ 10 xuống 1 cảnh báo tại scripts/check_wp_gate.py:92. check_portability.py mặc định, thêm slicer và riêng 16 tệp Python thay đổi đều 0 vi phạm. check_wp_gate.py --wp V2-19 --base main OK.
Chờ kiểm chéo độc lập. Chưa chạy Windows, suy luận nnU-Net với trọng số thật hay nghiệm thu lâm sàng.
