# V2-31 · BSP-M1-02 / BSP-M1-01 · team/V2-31
Adapter ghi và phát lại L8, pose, ống hàm dưới, lưới IOS, ma trận, bốn nhóm mốc và cửa sổ. Mỗi lượt hẹn Qt có cờ pending riêng, callback đã hủy không thể chốt lượt mới.
Mở phiên kiểm SHA-256, khôi phục CAD và ReviewGraph, bắt đầu lịch sử lệnh trống. Đăng ký cần chạy lại QC. Không tự duyệt.
Ca LOCAL_CLINIC_CBCT dùng khóa clinic_<jaw>_<token>, đối chiếu IVN-ID, hàm, manifest khi gắn và khi mở qua IVN_CLINIC_CASE_DIR. Giữ _ID và _PATH_IN_TEXT, chặn symlink.
Nút “Lưu phiên tại máy” lưu ngoài thư mục CBCT/IOS, loại ghi chú tự do, ẩn mã người dùng tùy chỉnh, giữ khóa QC. Chuyển máy cần đúng kho ca và catalog nếu có mã implant.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K2_canal_dossier.md §2.1 · x/tech/functions.sqlite BlueSkyPlan.exe CNervesSnapshot 0x140a96d60/0x140a97a90, BSP_CAD.dll Undo 0x18003e840, Redo 0x18003dc90, ClearUndoBuffer 0x18003b1e0 · x/tools/output/inventory/unique_binaries.csv · 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml (restoreActiveAlignmentModelMatrixUsingProperty).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft/src/history.rs và /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/hooks/useDebouncedValue.ts.
BSR_VS_OSS: Giữ snapshot ống và khôi phục ma trận như BSR. Dùng quy tắc xóa nhánh Redo sau sửa của DentCraft, hủy hẹn như Viewer, cô lập thêm callback Qt đã xếp hàng.
GENERALIZATION: 5 trục kể cả (1,1,7), 4 vòng lưu/mở liên tiếp, timer cũ sau Undo tại editor và panel, rẽ nhánh, đổi SHA, mã sai hàm, đường dẫn, symlink, sửa JSON rồi tính lại SHA. Không thay G1–G3.
| Kiểm tra | Kỳ vọng | Đo |
|---|---|---|
| Chóp LPS sau sửa và Redo (mm) | (5,2,13) | (5,2,13) |
| Sai số chóp sau mở hai mẫu | 0 mm | 0,000 mm mỗi mẫu, kiểm bằng đẳng thức |
REAL_CASES: Slicer 5.8.1 Qt/MRML scripts/slicer_session_roundtrip_check.py PASS real_lower Undo/Redo ×6 (3 điểm ống), real_upper ×5 (maxilla từ chối canal). Cả hai Save → Clear(0) → Open khớp pose, cửa sổ, ma trận MRML, 4 nhóm mốc, trạng thái/version/log ReviewGraph.
PythonSlicer cùng script PASS real_lower và real_upper gồm mask. Nhập DICOM/IOS tổng hợp, đổi kho ca và mở lại PASS trong cả hai runtime. scripts/slicer_session_check.py R46 synthetic PASS, tâm lệch 0,000 mm.
LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. .venv và PythonSlicer đều import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-31/ivn/__init__.py.
pytest -q -n 1 theo 5 file được giao · 124 passed in 3.65s. Thêm audit_v215, audit_v205, v2_15_clinic_import, implant_edit · 82 passed in 3.27s. check_portability.py OK (0).
Chờ kiểm chéo độc lập. Chưa kiểm trên Windows, chưa nghiệm thu lâm sàng. Không dùng dữ liệu bệnh nhân.
