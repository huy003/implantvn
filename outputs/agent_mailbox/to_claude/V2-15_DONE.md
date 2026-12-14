# V2-15 · team/V2-15 · base eaa8bfb · 14/12/2026 · chờ kiểm chéo
Bước 1 mở thư mục DICOM một series + IOS STL/PLY. Bắt buộc chọn hàm. FDI tùy chọn phải đúng hàm, chưa xác nhận. Hủy hộp thoại hoặc lỗi QC giữ ca cũ.
Bundle LOCAL_CLINIC_CBCT lưu riêng ở ~/ImplantVN/cases hoặc IVN_CLINIC_CASE_DIR, mã ngẫu nhiên, bỏ tên tệp, đường dẫn và thẻ định danh. Ảnh và lưới vẫn là dữ liệu nhạy cảm tại máy.
ShellSessionAdapter.bind_case đặt lại lịch sử, mốc, pose, QC và cổng. Không tự duyệt. Định dạng .ivnsess chỉ nhận phantom và mẫu ẩn danh nên ẩn Lưu phiên với ca mới.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K1_dicom_dossier.md và K8_segmentation_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x14059d890, 0x140783ea0, 0x140ad1cd0, 0x140835920, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml}.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/dicomLoader.ts, DentCraft/crates/dentcraft-io/src/{stl,ply}.rs, Slicer-FSP/Modules/OralSurgModuleHome/OralSurgModuleHome.py, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py.
BSR_VS_OSS: Giữ nhập theo hàm và điều kiện bước của wizard BSR. Dùng dicom_io kiểm chuỗi lát theo pháp tuyến và V2-09, chặn hình học lỗi thay vì chỉ cảnh báo như Viewer. Dùng mesh_io, mesh_qc, mesh_topology_report và runner DentalSegmentator của ivn.
GENERALIZATION: Hai hàm, ảnh xoay bất đẳng hướng, thư mục rỗng, file hỏng, tilt, affine suy biến/phản chiếu, NaN/Inf, sai đơn vị, mặt đảo, IOS hở, lỗi ghi, FDI sai hàm, đổi ca/worker trả muộn, SHA sai, thiếu nhãn. Không nới G1–G3.
| Kiểm tra tổng hợp | Đáp án | Đo |
|---|---|---|
| Voxel ijk (10,8,5), bước (2,2.5,3) mm | LPS (0,0,−30) mm, GV 1200 | (0,0,−30) mm, GV 1200. GV 12.25 giữ nguyên sau ghi/đọc |
| IOS kín phản chiếu và CT lệch ngang một lát 2 mm | Từ chối cả hai | 2/2 bị chặn. IOS hở không suy ra trái/phải từ file, cần kiểm tra đăng ký |
LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1. .venv chung và PythonSlicer 3.9.10 đều import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-15/ivn/__init__.py.
REAL_CASES: real_lower và real_upper từ IMPLANTVN_DEMO_BUNDLE_DIR. PythonSlicer cache draft_ai S1→4→7→9, về kiểm định khóa S2, đóng ca PASS. Slicer 5.8.1 Qt/MRML chạy cả ba script mẫu exit 0, 0 traceback. Có cảnh báo VTK/IMK.
slicer_l5_widgets_check.py cả hai PASS, IOS ESTIMATED chưa có TRE độc lập, 5.000 mm, 90°, xem trước 0.38 mm, xuất nghiên cứu 0.23 mm và chặn đầu vào lỗi.
slicer_chairside_check.py 350 px cả hai PASS, 4 trang 6 nhấp, 9 bước 7 nhấp, kiểm định khóa S2 khi thiếu duyệt S1, đóng scene PASS.
slicer_e2e_real_chain.py PASS. real_lower STL 14556 mặt, PDF 23816 byte. real_upper STL 17868 mặt, PDF 23656 byte.
Slicer --python-script slicer/ImplantVN/tests/test_v2_15_clinic_import.py PASS 350 px. DICOM+PLY, đổi hàm xóa FDI cũ, thiếu model không sinh mask, thử lại rồi chuyển real_lower hủy job, gỡ node cũ, lịch sử mới.
PythonSlicer DICOM+STL tổng hợp chạy nnU-Net thật không cache. Đã tách môi trường Python 3.9/3.11 sau lỗi import. Chạy lại 149.29 s chỉ có maxilla_skull nên từ chối gắn vào hàm dưới. Nhánh đủ nhãn dùng runner kiểm thử.
Hủy chặn nhận kết quả ngay. Runner đang suy luận có thể tiếp tục tới lúc trả về và dọn tệp tạm. Chưa chạy Windows, toàn repo hoặc nghiệm thu lâm sàng. Chỉ nghiên cứu nội bộ.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest -q -n 2 --dist loadfile trên 8 tệp được giao → 121 passed in 33.19s. check_portability.py mặc định và 6 tệp Python thay đổi đều 0 vi phạm.
Mở rộng toàn slicer/ImplantVN/tests + audit_v2ux, audit_v205, audit_v209, v2_05_labels_state_cancel, seg_runner, mesh_io, dicom_ingest_k1 → 556 passed, 4 skipped (thiếu VTK trong .venv), 48 warnings in 101.21s.
python scripts/check_wp_gate.py --wp V2-15 --base main → OK. Chờ kiểm chéo độc lập trước khi merge.
