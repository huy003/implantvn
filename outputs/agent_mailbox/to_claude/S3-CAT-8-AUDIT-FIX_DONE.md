# S3-CAT-8-AUDIT-FIX · FIX4 sau kiểm chéo 0093e2fb
P1 — ivn/catalog.py:2131,2149,3432 và ivn/drill_protocol.py:86,191 chặn MISSING_GUIDANCE_TYPE. Chế độ lạ vẫn bị chặn.
ImplantVNLib/logic/real_plan.py:425,710,799,954 và ui/main_shell.py:322 yêu cầu chế độ của catalog. Chỉ kit cũ khai rõ c_stop được đối chiếu theo schema drill_kits.
16 tệp fixture test, 2 kit mô phỏng Slicer và scripts/bench_v2_29_drill_protocol.py khai rõ c_stop. Mẫu cữ rời ở ivn/catalog.py:1930 cũng ghi rõ chế độ.
P2 — ivn/catalog.py:3765 so Fraction đúng bằng W − R. Không nới G1–G3, không đổi contract hoặc quyền duyệt.
P2/P3 — ui/drill_protocol_panel.py:1473,1517,1567 truyền chiều cao khóa và đối chiếu độ sâu danh định trước khi xác nhận nguồn hãng.
P3 — ivn/kit_compatibility_matrix.py:1685,1707 ẩn mũi và cữ trên dòng bị chặn. ivn/report_data.py:475,637 ghi chiều cao khóa trên bảng và tóm tắt PDF.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe 0x140973210, 0x1407ecf80, 0x1407eb900, 0x1407d4410, x/tools/output/BlueSkyPlan_Anatomy/report.json (DrillKit), danh mục 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/catalog/catalog_8_10.bsc và handpieces.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts:112–125 và Slicer-FSP/Modules/GenericImplCreator/GenericImplCreator.py:109–112.
BSR_VS_OSS: Giữ tổng chiều sâu BSR, cộng chiều cao khóa theo chế độ và tip từng bước. OSS có hình học ống và độ vượt cố định, không thay quy tắc cữ của Owner.
GENERALIZATION: tests/test_s3_cat_8_drill_protocol.py:492–560 kiểm protocol phẳng và cấu trúc, thiếu chế độ, sai 1 ULP ở cả 3 chế độ, thiếu khóa và đổi chiều cao khóa.
| Probe tổng hợp | Dự kiến | Đo được |
|---|---|---|
| W = 20,6 và R = 20,5 mm | 0,1 mm | 0,1 mm, chặn 0,1000009 và hai giá trị nextafter sát 0,1 |
| Khóa 1 mm trên 19,8 mm | 20,8 mm | 20,8 mm trên phiếu, builder, ma trận, không cảnh báo sai |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1. PythonSlicer báo NOT executable, python-real 3.9.10 với môi trường launcher và Slicer 5.8 Qt/MRML thật đều PASS real_lower, real_upper. Pose từ bundle, kit mô phỏng 17/18 mm, cữ 0,1 mm, thiếu chế độ bị chặn. Xem trước phiếu ở Qt, không xuất dữ liệu ca.
PYTHONPATH: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/S3-CAT-8-AUDIT-FIX/ivn/__init__.py (.venv chung).
pytest -q -p no:cacheprovider -n 2 --dist loadfile với IMPLANTVN_DEMO_BUNDLE_DIR, 33 tệp theo yêu cầu → 2 failed, 1890 passed in 246.71s. Không skip, không xfail.
Hai lỗi tái hiện trên git archive 0093e2fb sạch, 2 failed in 2.46s. tests/test_v2_65_topbar_drill_pdf_and_ortho_hook.py:998 vẫn bật nút dựng sau đổi pose. slicer/ImplantVN/tests/test_v2_33_guide_insertion_drill_ui.py:123 thiếu GuideExportPanel.ios tại guide_export_panel.py:3161.
Kiểm thêm 4 tệp fixture S2-2, V2-121, V2-166, V2-82 → 6 passed in 79.46s. Tổng 1.896 đạt, 2 hỏng ngoài phạm vi.
check_portability.py OK 0 violations, AST 3.9 OK. Cần kiểm chéo độc lập và xử lý 2 lỗi trước merge. Chưa nghiệm thu Windows hay lâm sàng.
