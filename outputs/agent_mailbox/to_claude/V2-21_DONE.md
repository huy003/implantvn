# V2-21 · team/V2-21 · Chờ codex2/gpro kiểm chéo độc lập
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K4_multi_implant_dossier.md, K9_prosthetic_mesh_dossier.md và x/tech/functions.sqlite · BlueSkyPlan.exe!0x140b2e640, BSP_CAD.dll!0x1800eb730/0x1800ec330/0x1800ef860/0x180268f30/0x180275c80 (cung, contour, tiếp tuyến, nhãn hàm), 0x180106b10/0x180108510/0x18004ae70 (va chạm và ghép).
x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_ChangeLog.txt, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml (Position Crowns), danh mục catalog/teeth/catalog_Mitch_Hurst_Pontic_Library.bsc. Ma trận B09/D10/F14/H02.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/safety.ts:28–70,174–188 và guideValidate.ts:65–80, DentCraft/crates/dentcraft-design/src/contacts.rs:17–79, crown.rs:995–1028, dentcraft-workflow/src/lib.rs:362–381, CrownBench/evaluators.py:75–102.
BSR_VS_OSS: Giữ hướng platform→chóp, đo đoạn tâm như OSS, GJK K4 tính mép nón cụt và khối ngoài thân/lip riêng. Kiểm cả cặp xa và trục đảo. Dùng khung từng đoạn theo BSR, pontic V2-10, connector elip IVN, hợp SDF một lượt theo crown_tibase, BVH V2-02 hai chiều thay cho dấu pháp tuyến tại đỉnh.
planner.evaluate_multi_implant_plan kiểm catalog, kit và mũi từng trụ. Trục +Z của pose là hướng lắp chung do caller cấp. Kiểm tia ngược từ từng platform đến đúng mão. Đánh giá tĩnh, chưa mô phỏng lắp máng qua undercut.
GENERALIZATION: 2–6 trụ, 1–15 cặp, thiếu kit/chiều dài, trục đảo, chạm đúng lip, hai vòng cắt rời, vật cản lọt hẳn trong connector, biên FOV, mặt hở, NaN/Inf, phản chiếu. Không sửa G1–G3, không nới ngưỡng, không ghi đè plan.
| Phantom | Chuẩn | Đo |
|---|---|---|
| Song song Ø4, sleeve Ø6, bước 8 mm | tâm/mép/ống 8/4/2 mm | 8/4/2 |
| Nghiêng ±10°, cổ cách 16 mm, dài 10 mm | 20°, tâm 12,527036, mép 8,587805 mm | đúng cả 4 pose, chặn góc |
| EDT sau cận K7 và ngân sách 0,2 mm, ống/xoang/vỏ | 7,9971/9,9971/5,9971 mm | 7,998/9,997/5,997 mm |
| Elip 2×2,4 mm, lưới 0,4 mm | π×1,2 = 3,76991 mm² | 3,68481 mm², 1,997×2,38554 mm. Tiết diện đo theo lát cách ≤ bước lưới |
| Cầu 5 đơn vị, 3 pose | hở 1 mm, χ2 | sai số <2e−6 mm, 1 mảnh, χ2, 0 tự cắt. Pontic bất đối xứng xoay/dịch seed 21/24, lệch đỉnh ≤3,36e−14 mm |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 scripts/bench_v2_21_multi_implant.py qua IMPLANTVN_DEMO_BUNDLE_DIR. real_lower R45–47 / real_upper R14–16, FDI, pose, kit, ngưỡng và xác nhận mão mô phỏng.
IOS đăng ký ESTIMATED, bao lồi phần tư phía cổ làm đại diện nướu, răng đối diện từ mask CBCT. Hai ca tâm platform 14 mm, đoạn tâm 12,95328 mm, mép 9,45808 mm, phân kỳ 6°, lệch 3°/trụ, khe sleeve 8,42691 mm.
Cầu 12.520/9.532 mặt, mỗi cầu kín 1 mảnh χ2, 0 tự giao, 2 connector 8,165 mm². Hở nướu 2,314/1,553 mm, đối 2,339/1,973 mm, cận nhỏ nhất 1,265/1,261 mm. Cả hai chặn sleeve giao và đối diện xuyên pontic.
Cả hai kế hoạch bị chặn do biên xương −0,2 mm sau ngân sách. Ống hàm dưới 5,067/6,169 mm. Thiếu mask xoang hàm trên → null và sinus_unknown. Cầu chỉ là vỏ ngoài ESTIMATED cần bác sĩ xác nhận, chưa chế tác, UI, Windows hay nghiệm thu lâm sàng.
PYTHONPATH=$PWD · .venv chung và PythonSlicer đều nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-21/ivn/__init__.py. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
pytest -q -n 2 --dist loadfile · V2-21 (34 bài), V2-02/03/04/10/12, test_crown_eval.py, test_planner*.py và test_multi_implant.py → 290 passed in 155.29s.
Kiểm thêm 50 pose ngẫu nhiên × 5 khe vành −0,001/0/+0,001/0,2±1e−8 mm. 250/250 đúng phía ngưỡng 0,2 mm, sai số lớn nhất 1,72e−14 mm.
pytest -q -n 2 --dist loadfile (thu thập tests trước khi thêm file unit mới) → 2 failed, 5539 passed, 42 skipped, 3 xfailed, 50 warnings in 1936.71s. Bộ 290 phía trên đã chạy trên bản cuối.
Lỗi nền tests/test_audit_a1121_22.py:179 test_preview_cleanup_and_no_promotion[upper,audit] tái hiện 2/2 khi nạp nguyên ivn/planner.py và ivn/multi_implant.py từ git show b3a5f13. Mock thiếu result.metadata, guide_export_panel.py:737 (f6ad4f1) xóa node khi gặp AttributeError. Ngoài phạm vi, không sửa hay xfail, chưa đủ điều kiện merge.
check_portability.py → 0 vi phạm. check_wp_gate.py --wp V2-21 --base main → OK. git diff --cached --check sạch.
