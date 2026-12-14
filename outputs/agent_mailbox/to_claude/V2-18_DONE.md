# V2-18 · Hồi quy Slicer và kiểm tra Windows
Nhánh team/V2-18 từ 031033d (cây c83a7536). Chỉ sửa 3 script, thêm bộ quét, unit test và biên bản. Smoke giữ nguyên.
Mở Nâng cao, chọn audit, bật IVN_SHOW_PHANTOM trước khi tạo widget R46, dùng nút Nạp ca đã chọn và tài khoản mặc định của UI. Không tạo ô mã bác sĩ.
Ca mẫu dùng nguồn mà UI phát hiện, kể cả khi chỉ có IMPLANTVN_DEMO_BUNDLE_DIR. Thiếu một trong hai ca sẽ báo lỗi thay vì SKIP.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K2_canal_dossier.md §2–3, x/tech/functions.sqlite BlueSkyPlan.exe!0x140557390, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py, DentCraft/crates/dentcraft/src/step_parameters.rs:169–176, Dental-CBCT-Viewer/src/core/implantGeometry.ts, dentistry-implant-planner/tests/test_phantom.py:687–696.
BSR_VS_OSS: Giữ kiểm luồng điều kiện và khôi phục trạng thái của wizard BSR. Đối chiếu liên kết nút Qt và trạng thái trước/sau Undo, Redo với Slicer-FSP và DentCraft. Không đổi thuật toán hay ngưỡng.
GENERALIZATION: AST so với gốc giữ đủ 35/35, 38/38, 11/11 nút assert, raise, need ở edit, session, real_sample. Test nhánh Windows, alias, môi trường con, mã hóa và tệp hỏng.
LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1. .venv chung và PythonSlicer 3.9.10 import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-18/ivn/__init__.py.
REAL_CASES: PythonSlicer nạp 5 mask mỗi ca. Slicer 5.8.1 Qt/MRML slicer_real_sample_check.py PASS real_lower và real_upper, kiểm FDI qua widget, bước 1–3 trong phiên kiểm thử, bước 4–9 khóa và nêu lý do, exit 0, 0 traceback.
Phantom R46 session PASS, lưu cửa sổ, Undo ×2, Redo ×2, mở phiên mới khớp pose và đỉnh, sai số tâm 0.000 mm. Implant edit PASS, dịch 2 mm về ống, số đo 3.970 → 1.970 mm, chặn FAIL, Undo và khôi phục đúng. Smoke R46/R16 PASS 8/8.
Chairside PASS hai hàm, 4 trang đóng ngăn nâng cao và 9 bước demo, audit chặn S2 khi S1 chưa duyệt, đóng cảnh PASS, exit 0 và 0 traceback.
L5 widgets PASS hai hàm, 5.000 mm, 90°, 11 độ sâu GV UNCALIBRATED, MPR +30° sâu 4 mm, khớp IOS ESTIMATED, preview 0.38 mm và xuất 0.23 mm RESEARCH ONLY, chặn đầu vào sai.
6/6 script Slicer exit 0, 0 traceback. Có cảnh báo VTK về API Markups cũ. Launcher tại ~/Applications/Slicer.app/Contents/MacOS/Slicer --no-splash --no-main-window.
LANG=C LC_ALL=C PYTHONUTF8=0, đọc ASCII và compile 3 script, smoke, L5 và E2E PASS.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD" pytest -q -n 2 --dist loadfile trên 7 tệp yêu cầu → 120 passed in 43.32s. Unit test V2-18 cùng test_portability.py → 67 passed.
Pytest toàn repo theo testpaths → 5128 passed, 42 skipped, 3 xfailed, 50 warnings in 1813.95s. Hai test bổ sung sau lúc thu thập đã qua ở cả hai nhóm trên.
check_portability.py mặc định và quét thêm slicer/ → OK, 0 portability violations found.
check_windows_readiness.py quét 208 tệp Python. Không thấy đường dẫn macOS mục tiêu, fork hay tín hiệu POSIX thiếu bảo vệ. 9 vị trí subprocess chưa xác nhận PYTHONUTF8=1, kể cả lệnh ngoài Python.
Vị trí cần xem xét gồm ivn/seg_runner.py:1121 và trong scripts/ gồm build_demo_video.py:114, check_wp_gate.py:92, collect_logs.py:152, make_snapshot.py:13, run_all_checks.py:68, run_demo.py:156, test_py39.py:50, workstation_check.py:46.
scripts/check_wp_gate.py --wp V2-18 --base main → OK. Không merge, không push.
Chỉ thử kỹ thuật trên macOS với cache. Chưa chạy máy Windows hoặc nghiệm thu lâm sàng. Cần kiểm chéo độc lập.
