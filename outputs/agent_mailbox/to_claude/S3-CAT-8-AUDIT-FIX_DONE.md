# S3-CAT-8-AUDIT-FIX — bàn giao để kiểm chéo
Đã tái hiện 4 P1 trước sửa, hai ca đều lỗi validate ở hai cữ hãng W = R. Không sửa contract, ngưỡng hay quyền duyệt.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe 0x140973210, 0x1407ecf80, 0x1407eb900, 0x1407d4410, x/tools/output/BlueSkyPlan_Anatomy/report.json (DrillKit), 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/catalog/catalog_8_10.bsc và handpieces.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ — Dental-CBCT-Viewer/src/core/guideValidate.ts, Slicer-FSP/Modules/GenericImplCreator/GenericImplCreator.py, dentistry-implant-planner/dentistry/implants.py.
BSR_VS_OSS: Giữ quan hệ implant–kit–ống và tổng chiều sâu BSR, cộng key và tip từng bước theo protocol. OSS chỉ có kiểm lỗ, độ vượt cố định hoặc kích thước chung, không thay quy tắc cữ của Owner.
GENERALIZATION: Fraction và nextafter ±1 ULP, hai tip 0,3/0,7. Catalog, builder → validate → QC → báo cáo và ma trận, cả khi thêm chiều dài dự phòng. Giá trị đo trùng kỳ vọng từng ô, không nới G1–G3.
| Chế độ | R (mm) | W < R | W = R | W > R |
|---|---|---|---|---|
| c_stop | 41/2 | chặn | chặn | qua |
| integrated_collar | 41/2 | chặn | qua | qua |
| sleeve_in_sleeve | 43/2 | chặn | qua | qua |
| không biết | 41/2 | chặn | chặn | chặn |
Hai cữ hãng ở biên chỉ nhận collar vắng/0. Giữ đối chiếu hình học danh nghĩa cũ khi không có chế độ và W từng bước.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, PythonSlicer báo NOT executable, dùng python-real 3.9.10 Slicer 5.8 với môi trường từ launcher. real_lower 9/9 PASS, real_upper 9/9 PASS, đăng ký và pose từ bundle, kit mô phỏng, builder/validate/QC/report. Chưa chạy GUI, Windows hay nghiệm thu lâm sàng.
Archive thật trích ngoài repo, không lưu .bsc/dump mới. Kiểm CRC, hash SQLite và 31 mục khớp, integrity_check OK, 0 cột password. Lọc từng INSERT. Không xóa bản sao cũ của người dùng.
Chặn đầu ra trong checkout Git kể cả khác hoa thường và symlink. Test lỗi khi dựng/thay SQLite giữ nguyên bản cũ, URI có %2e và #.
Phiếu không đổi, 205 dòng, 250 ô thiếu trên 187 dòng. 99 ô chắc chắn, 56 mơ hồ gồm 38 apex. Một kit/protocol, không tự chọn khi đồng hạng, 2.112/2.135 bước BSP chưa ghép.
PYTHONPATH: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/S3-CAT-8-AUDIT-FIX/ivn/__init__.py (.venv chung).
pytest -q -p no:cacheprovider (3 file theo yêu cầu) → 159 passed in 27.65s. 23 test hồi quy mới PASS.
pytest -q -p no:cacheprovider -n 3 --dist loadfile -k "drill or catalog or kit_compat" tests slicer/ImplantVN/tests → 2 failed, 1634 passed in 222.02s. Chưa chạy toàn bộ ngoài nhóm được giao.
Cả hai lỗi UI tái hiện riêng trên git archive 9da1d406 sạch. tests/test_v2_65_topbar_drill_pdf_and_ortho_hook.py:996 vẫn bật nút dựng khi đổi pose. slicer/ImplantVN/tests/test_v2_33_guide_insertion_drill_ui.py:123 thiếu GuideExportPanel.ios tại guide_export_panel.py:3161. Ngoài phạm vi, cần Lead xử lý trước merge.
check_portability.py OK 0 violations, check_windows_readiness.py --strict 384 files 0 findings, AST Python 3.9 PASS. Chờ kiểm chéo độc lập.
