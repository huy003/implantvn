# V2-38 · team/V2-38 từ main f5d94ef · chờ kiểm chéo độc lập
Tạo FEATURE_PARITY_UPDATE_2026-12-15_FINAL.md và IMPLANTVN_PARITY_MATRIX_2026-12-15_FINAL.csv trong docs/audit. Giữ ba bản cũ và tracker.
V2-26 đến V2-37 · 14 ID tăng, 21 giữ nguyên. L4+ 35/35, L5+ 33/35, L6 23/35, L7 0/35. M3-05, M5-05 và M4-05 chỉ L5 do thiếu cận RBH hoặc bite/SHOT.
Đã kiểm git ls-tree, AST và lịch sử f5d94ef (tree 204c412ada47cee64a3a280f6481b6eb499a2443). CSV 345 đường dẫn, 118 cặp file:symbol, 95 SHA. Tracker 145, 131, 16 gồm main_commit và ivn_base.
Kiểm riêng 49/49 tệp OSS và 3 SHA-256 R-25. 60/60 mục nhóm A có kiểm chéo, giữ nguyên 41 mục B và 3 trạng thái nguồn OPEN.
AUDIT-V219 P2-2 · validate_package từ chối hugging_parameters lạc khi thiếu kết quả, cả khi không truyền options. Cho phép vắng, null hoặc {} khi tắt.
AUDIT-V226 P2-1 · Launch_ImplantVN.bat bỏ ngoặc kép ở cả hai biến trước if exist, ưu tiên IMPLANTVN_SLICER_EXE. Kiểm tĩnh trên Mac.
AUDIT-V231 P2-1 · Phiên điều phối cho phép thêm logic/shell_logic.py để đặt property plan_edit có callback tùy chọn. ui/session_adapter.py bọc timer khi gắn editor, kể cả trước tín hiệu đầu tiên.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_F_bsp_guide_body_L3.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x140b0ff80 → 0x140bbe0d0 và 0x140bbeb50, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts và planIO.ts, DentCraft/crates/dentcraft-case/src/case.rs, Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py.
BSR_VS_OSS: Giữ nguyên tham số Hugger và trình tự lưu trạng thái, đối chiếu cách OSS kiểm dữ liệu trước xuất và nối tín hiệu Qt. Siết nhất quán metadata và vòng đời timer, không đổi thuật toán, dung sai hoặc G1–G3.
GENERALIZATION: Synthetic thử thiếu/false/null, sai kiểu và thông số lạc, editor đồng bộ hoặc tạo sau bind_case, gán lại, Undo trực tiếp rồi phát trễ callback cũ và phát lặp callback mới. Phiên bản kỳ vọng +1, đo +1.
PYTHONPATH=$PWD · .venv, PythonSlicer và Slicer dùng /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-38/ivn/__init__.py.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q -n 1 · 6 tệp chỉ định 116 passed in 21.26s. Bổ sung session_adapter, slicer_shell, workflow_modes, V2-15 clinic, V2-36 reg, V2-19 hardening 121 passed in 5.53s. Không chạy toàn bộ theo yêu cầu.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR · scripts/slicer_session_roundtrip_check.py PythonSlicer và Slicer 5.8.1 Qt/MRML PASS real_lower Undo/Redo ×6, 3 điểm ống và real_upper ×5, 0 điểm. Cả hai lệch chóp 0,000 mm, 4 nhóm mốc, 1 cửa sổ, graph và log khớp.
Hai runtime kiểm kho ca mô phỏng sau khi di chuyển, exit 0. PythonSlicer báo No module named 'logic' khi nạp slicer, Qt cảnh báo API Markups cũ.
check_portability.py 0 vi phạm, check_windows_readiness.py 254 file 0 cảnh báo, check_wp_gate.py --wp V2-38 --base main OK.
Chưa chạy Windows thật, suy luận nnU-Net đủ nhãn với trọng số lâm sàng hoặc nghiệm thu lâm sàng. Không tự duyệt.
