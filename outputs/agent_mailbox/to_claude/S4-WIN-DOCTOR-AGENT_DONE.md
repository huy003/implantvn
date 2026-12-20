# S4-WIN-DOCTOR-AGENT · UNVERIFIED_ON_WINDOWS

- Nhánh team/S4-WIN-DOCTOR-AGENT trên 9aa6e5d4. Bàn giao để kiểm chéo độc lập khác hãng trước khi merge.
- Bridge Windows chỉ nghe 127.0.0.1, HTTPServer đơn luồng. MCP stdio trên Mac có 13 công cụ. Thiếu UIA thì chỉ quan sát.
- Cấm thao tác duyệt theo từ nguyên vẹn. Mặc định uia_only giữ ảnh BSR tại máy. SoM phantom cần tham chiếu quyết định Owner và YES-PHANTOM tại console.
- Đo hai ứng dụng bằng đồng hồ monotonic, làm tròn đến mili giây (giữ micro giây với khoảng dưới 1 ms) để CSV qua bộ lọc chuỗi số dài. Đo lại bước dở dang nếu khởi động lại bridge.
- BSR ghi bằng capture.main step --elapsed-s --screenshot. Đã chạy pipe MCP đủ 9 bước, kiểm tra ảnh tạm, manifest và báo cáo thật từ finalize --run-benchmark trên dữ liệu tổng hợp.
- BSR_READ: x/kb/coverage_manifest.json CScreenshotExportDialog, x/tech/functions.sqlite BlueSkyPlan.exe!0x1400527f0, x/tools/output/inventory/binaries.csv và BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe trong 01_Original_Archive-004.7z.
- OSS_READ: opensource/SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py, onApplyClicked và các hộp thoại.
- BSR_VS_OSS: Nhận diện tiến trình theo danh sách đóng. Dừng khi gặp hộp thoại, không xuất tiêu đề, không dùng lại mã hay tài sản BSR.
- GENERALIZATION: DPI 100/125/150%, màn hình gốc âm, PNG nhiễu, giới hạn UIA, 6 đường chặn duyệt, 3 cách ngắt, aHash và giới hạn chọn, HTTP loopback thật với desktop mô phỏng.
- REAL_CASES: PythonSlicer 3.9.10 Rosetta UTF-8 qua IMPLANTVN_DEMO_BUNDLE_DIR, real_lower và real_upper 2/2 PASS kiểm tra manifest, SoM và aHash trong RAM trên lát cắt giữa. Không xuất ảnh.
- Cả hai Python xác nhận ivn.__file__ thuộc worktree này, AST 3.9 đạt 5/5. Portability 0 vi phạm, Windows readiness --strict 379 tệp, 0 phát hiện.
- Trước commit, pytest -o addopts="" -q đạt 145 passed (.venv 3.14.6, S4 + S3-PKG-4 + repo readiness) và 135 passed (PythonSlicer 3.9.10 x86_64, S4 + S3-PKG-4).
- Mỗi lượt trên dành riêng test_real_tracked_repository_smoke cho cây Git sạch sau commit. Kết quả chạy lại toàn bộ danh sách WP ghi trong báo cáo bàn giao.
- Chờ Ngày 1 trên Windows RTX thuê kiểm tra tên exe, UIA, RDP, tunnel, GDI, SendInput và ngắt khẩn cấp. Chưa nghiệm thu lâm sàng.
