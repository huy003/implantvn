# S3-PKG-4 · Bàn giao Windows để kiểm chéo độc lập

- Nhánh team/S3-PKG-4-WINDOWS-FRIEND-HANDOFF, gốc a9ec9d55. Chỉ sửa 7 tệp được giao.
- setup_windows.ps1 ASCII, 209 dòng CRLF. Build 3 DLL, xác minh manifest, dò Slicer, kiểm máy, tùy chọn GPU và mở demo.
- ZIP có 897 tệp được băm và một manifest. Loại hai bài kiểm thử cũ test_v2_167_guide_bridge_strength_and_cantilever_wing_qc.py và test_v2_216_adapter_gbr_tenting_qc.py vì nhúng đường dẫn cá nhân.
- ZIP không chứa ca mẫu hay tracker nghiên cứu. Runbook dùng -SkipTests cho demo sau khi kiểm ZIP và máy riêng. Kiểm thử phát hành cần bản nguồn đầy đủ.
- BSR_READ: x/kb/coverage_manifest.json CScreenshotExportDialog, x/tech/functions.sqlite BlueSkyPlan.exe!0x1400527f0, x/tools/output/inventory/all_files.csv và mục wizard.xml trong 01_Original_Archive-004.7z.
- OSS_READ: dentistry-implant-planner/scripts/package_weights.py trong opensource, cơ chế lập manifest và tách đường dẫn cục bộ.
- BSR_VS_OSS: Người vận hành tự xuất dữ liệu. Dùng SHA-256 và số byte để đối chiếu tại chỗ, không sao chép tài sản BSR vào gói.
- Dùng .venv chung Python 3.14.6. Đã assert Path(ivn.__file__).resolve().parent.parent == Path.cwd() trong worktree trên cả hai runtime.
- Bản Git sạch tạm chứa đúng 6 tệp triển khai, đối chiếu từng byte trước commit. 57/57 test mới đạt cả .venv và PythonSlicer 3.9.10 x86_64. AST 3.9 đạt 3/3.
- Chạy python -m pytest -o addopts="" trên 9 bộ bắt buộc với .venv chung. 353 passed, 3 failed in 313.70s. Không bỏ qua test lỗi.
- Phép thử tổng hợp chạy benchmark_vs_bsr.py thật với hai STL, hai kế hoạch và thời gian hai bước, giữ cả bước DIBIX chậm hơn.
- REAL_CASES: PythonSlicer Rosetta với LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 nạp r46 và r16 dựng tại máy từ ZIP, real_lower và real_upper nạp ngoài qua IMPLANTVN_DEMO_BUNDLE_DIR, cả 4 PASS.
- dibix_windows_package_check.py --json PASS CPU_CHAIRSIDE, 4/4 launcher, 15/15 entrypoint. Portability 0, Windows readiness --strict 375 tệp, 0 phát hiện.
- Gốc a9ec9d55 sạch tái hiện 3 lỗi trong 2 bộ test (24 đạt). Hai mock open_case trong test_v2_26_launcher.py không nhận async_load. test_s3_pkg_3_win_native_dll_packaging.py báo thiếu 3 symbol ivn_bvh_ray_* trong builder.
- Không sửa tệp ngoài phạm vi. Chờ xử lý lỗi nền và kiểm chéo trước merge. Chưa chạy Windows, GDI, MSVC, RTX, đối đầu BSR thật hoặc nghiệm thu lâm sàng.
