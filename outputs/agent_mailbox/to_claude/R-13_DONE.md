# R-13 · Nghiên cứu tĩnh, chờ kiểm chéo
Dossier và sổ kiểm ở docs/research/R-13_bsr_exhaustion_splint_exports.md và docs/research/R-13_new_gaps.json.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/exhaust/shards/R-13_*.jsonl, x/tech/functions.sqlite immutable=1, x/tools/output/inventory/unique_binaries.csv, 01_Original_Archive-004.7z (Launcher/Splint.exe, BlueSkyPlan4/*Export.exe, wizard.xml, CNNRuntime/models/models.xml). SP!0x1403b9710, 0x1403cf460, XN!0x1405e3959, 0x140165340, NV!0x1401118b0, MN!0x140112e80.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/axis.rs, Dental-CBCT-Viewer/src/core/registrationError.ts, Slicer-FSP/Modules/RegisterModule/RegisterModule.py. Quét 1.601 file .rs/.py/.ts ở 13 repo.
BSR_VS_OSS: Giữ công thức và descriptor BSR làm mốc. OSS hỗ trợ kiểm độ suy biến landmark, tìm trục và đo undercut. Chưa có benchmark chứng minh ưu thế. Không thay code, preset hoặc tracker.
TRACKER_IDS: BSR-WIZARD-BITE-CATALOG BSR-GUIDE-CURVE-DS BSR-REPORT-DRILL BSR-VNS-BITE-UNCLASSIFIED
COVERAGE: mark-batch 4859 OK, đọc lại khớp từng note. 4763/4763 chính (4589 L1, 174 L3), 0 chưa khảo sát. 57 backlog (33 L1, 24 L2). Đủ 2737 FUN trong JSON (2690 L1, 8 assembly, 39 L3 thêm vào manifest).
FINDING: RowMajorMatrixPB bắt buộc sint32 cho row/col và double packed. Khi ép chạy encoder hiện tại, 4 giải ra 2. Mặc định chặn. Đường xuất JSON nghiên cứu không gọi encoder này.
GENERALIZATION: FDI 32/32, pose tịnh tiến có sai số max 0, I4 cho hai tiền tố khác nhau dù cùng 135 B. Đề nghị Lead kiểm decoder độc lập, trục suy biến và biên cache.
PYTHONPATH: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/R-13/ivn/__init__.py trong cả venv và PythonSlicer.
PYTEST: python -m pytest -q tests/test_nav_export.py tests/test_insertion.py tests/test_guide_window.py tests/test_guide_body.py → 136 passed, 2 skipped in 338.66s.
VTK: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer, pytest 8.4.2 tests/test_insertion.py -k test_vtk_ → 2 passed, 28 deselected in 4.68s.
SCOPE: Chỉ tài liệu, kiểm synthetic chọn lọc. Chưa chạy toàn suite, real_lower/real_upper, thiết bị hãng hoặc kiểm định lâm sàng. Không tự nghiệm thu.
