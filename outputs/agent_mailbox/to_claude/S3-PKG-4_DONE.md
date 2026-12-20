# S3-PKG-4 R2 · Bàn giao Windows để kiểm chéo lại

- Nhánh team/S3-PKG-4-WINDOWS-FRIEND-HANDOFF, R2 trên 80a6a896, đúng 7 tệp được giao.
- P1-1 bọc 7 lệnh bằng try/finally, tạm dùng Continue, giữ mã thoát và khôi phục ErrorActionPreference. setup_windows.ps1 258 dòng CRLF, ASCII, không BOM.
- P2-1 hướng dẫn xác minh SHA-256 và ZIP trước Unblock-File và RemoteSigned chỉ trong phiên PowerShell. P2-2 quét đường dẫn máy đóng gói khi build, xác minh ZIP độc lập với tài khoản người nhận.
- P3-1 chỉ chấp nhận liên kết gốc Darwin đúng đích trong /private. P3-2 hiển thị tiến độ GPU. P3-3 chỉ giữ 8 loại chunk PNG. P3-4 gọi DPI trước khi đo màn hình. P3-5 chặn CONIN$ và CONOUT$.
- BSR_READ: x/kb/coverage_manifest.json CScreenshotExportDialog, x/tech/functions.sqlite BlueSkyPlan.exe!0x1400527f0, x/tools/output/inventory/all_files.csv và mục wizard.xml trong 01_Original_Archive-004.7z.
- OSS_READ: dentistry-implant-planner/scripts/package_weights.py trong opensource, cơ chế lập manifest và tách đường dẫn cục bộ.
- BSR_VS_OSS: Người vận hành tự xuất dữ liệu. Dùng SHA-256 và số byte để đối chiếu tại chỗ, không sao chép tài sản BSR vào gói.
- Kiểm trước commit trên bản Git sạch tạm để giữ nguyên chốt từ chối cây bẩn. Đã so từng byte với worktree. Python 3.14.6 và Rosetta PythonSlicer 3.9.10 xác nhận Path(ivn.__file__).resolve().parent.parent == Path.cwd(), AST 3.9 đạt 3/3.
- .venv chung chạy python -m pytest -q -o addopts="" trên 7 bộ R2, 341 passed in 213.41s, 0 lỗi, 0 bỏ qua. Cổng check_wp_gate.py --wp S3-PKG-4 --base main đạt OK.
- Riêng test_s3_pkg_4_windows_handoff_packager.py đạt 69/69 trên cả hai runtime, gồm thử tên tài khoản Clinic với ZIP thật và đối chiếu benchmark tổng hợp.
- Đóng và xác minh /tmp/s3_pkg_4_r2_smoke.zip đạt 897 tệp khớp từng byte và 1 manifest, tên dài nhất 87 ký tự. Đã xóa ZIP thử.
- REAL_CASES: PythonSlicer Rosetta với LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 nạp r46, r16, real_lower và real_upper qua IMPLANTVN_DEMO_BUNDLE_DIR từ bản giải nén, 4/4 PASS. Không có dữ liệu ca trong ZIP.
- dibix_windows_package_check.py --json PASS CPU_CHAIRSIDE, 4/4 launcher, 15/15 entrypoint. Portability 0, Windows readiness --strict 375 tệp, 0 phát hiện.
- Hai bộ ngoài danh sách R2 từng có 3 lỗi trên gốc a9ec9d55 gồm 2 mock open_case không nhận async_load và 1 chênh lệch ABI ivn_bvh_ray_*. Không sửa ngoài phạm vi.
- Kiểm PowerShell bằng phân tích tĩnh và DPI bằng mô phỏng. Chờ kiểm chéo R2, Windows thật, GDI, MSVC và RTX. Chưa nghiệm thu lâm sàng.
