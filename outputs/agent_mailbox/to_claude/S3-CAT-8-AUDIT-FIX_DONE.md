# S3-CAT-8-AUDIT-FIX — bàn giao để kiểm chéo
FIX2 sau kiểm chéo lần hai. Tái hiện 3 P1 về chiều dài dự phòng, thiếu W và cữ 0 khi thiếu chế độ. Giữ nguyên ngưỡng, contract và quyền duyệt.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe 0x140973210, 0x1407ecf80, 0x1407eb900, 0x1407d4410, x/tools/output/BlueSkyPlan_Anatomy/report.json (DrillKit), 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/catalog/catalog_8_10.bsc và handpieces.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ — Dental-CBCT-Viewer/src/core/guideValidate.ts, Slicer-FSP/Modules/GenericImplCreator/GenericImplCreator.py, dentistry-implant-planner/dentistry/implants.py.
BSR_VS_OSS: Giữ quan hệ implant–kit–ống và tổng chiều sâu BSR, cộng key và tip từng bước theo protocol. OSS chỉ có kiểm lỗ, độ vượt cố định hoặc kích thước chung, không thay quy tắc cữ của Owner.
GENERALIZATION: Fraction và nextafter ±1 ULP quanh R ở từng bước với tip 0,3/0,5/0,7. 72 tổ hợp × có/không có mũi dự phòng, protocol phẳng và cấu trúc. Catalog, builder, validate, QC, báo cáo và ma trận đều đúng kỳ vọng, không nới G1–G3.
| Chế độ | R (mm) | W < R | W = R | W > R |
|---|---|---|---|---|
| c_stop | 41/2 | chặn | chặn | qua |
| integrated_collar | 41/2 | chặn | qua | qua |
| sleeve_in_sleeve | 43/2 | chặn | qua | qua |
| không biết | 41/2 | chặn | chặn | chặn |
W và R lấy cùng bước cuối. W = 20,6/21,6, R = 20,5/21,5 và dự phòng bằng R cho cao cữ dự kiến và đo được 0,1 mm. Giữ kiểm há miệng theo bước dài nhất.
Thiếu W trong trình tự khoan → DRILL_PROTOCOL_INVALID. Chỉ hai cữ hãng tại W = R nhận collar vắng/0. Dòng hình học cũ không chế độ, tip bằng 0, không W/collar giữ đối chiếu danh nghĩa, không kết luận cữ 0.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1. PythonSlicer báo NOT executable, dùng python-real 3.9.10 với môi trường launcher. real_lower 19/19, real_upper 19/19. Chạy thêm GUI Qt/MRML Slicer 5.8 thật ở chế độ --no-main-window, cả hai ca 19/19 mỗi ca. Pose từ bundle, kit mô phỏng, panel, builder, validate, QC, báo cáo. Chưa nghiệm thu Windows hoặc lâm sàng.
Archive thật trích ngoài repo, không ghi .bsc/dump. CRC, hash SQLite và 31 mục khớp, integrity_check OK, 0 cột password. Thay trường bằng NULL trên byte INSERT trước khi giải mã UTF-8 rồi bỏ cột trước khi thực thi.
Kiểm 8 bảng, cột bắt buộc và hãng yêu cầu trên SQLite tạm. Dump rỗng CRC hợp lệ, thiếu bảng/cột/hãng hoặc thay tệp lỗi đều giữ bản cũ.
Giữ ánh xạ A-1/A1 theo mã gốc, báo mơ hồ khi chỉ còn khóa chuẩn hóa. Q7/Q7S → LỆCH khi ghép được, không điền ô thiếu. 14 bước Osstem đồng hạng kit → CHỈ PDF.
Phiếu gốc 205 dòng, 250 ô thiếu trên 187 dòng. 70 KHỚP, 64 LỆCH, 71 CHỈ PDF. 81 ô chắc chắn, 38 mơ hồ. 2.126/2.135 bước BSP chưa ghép.
PYTHONPATH: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/S3-CAT-8-AUDIT-FIX/ivn/__init__.py (.venv chung).
pytest -q -p no:cacheprovider (5 file S3-CAT-5/6/8 và test_audit_v219) → 287 passed in 74.30s. Kiểm lại 34 test BSP sau khi tăng độ khó ca va chạm mã → 34 passed.
pytest -q -p no:cacheprovider -n 4 --dist loadfile -k "drill or catalog or kit_compat or s3_cat_5 or s3_cat_6 or s3_cat_8 or audit_v219" tests slicer/ImplantVN/tests → 2 failed, 1871 passed in 347.53s. Chỉ chạy nhóm được giao.
Cả hai lỗi UI tái hiện riêng trên git archive 9da1d406 sạch. tests/test_v2_65_topbar_drill_pdf_and_ortho_hook.py:996 vẫn bật nút dựng khi đổi pose. slicer/ImplantVN/tests/test_v2_33_guide_insertion_drill_ui.py:123 thiếu GuideExportPanel.ios tại guide_export_panel.py:3161. Ngoài phạm vi, cần Lead xử lý trước merge.
check_portability.py OK 0 violations, check_windows_readiness.py --strict 384 files 0 findings, AST Python 3.9 PASS. Chờ kiểm chéo độc lập.
