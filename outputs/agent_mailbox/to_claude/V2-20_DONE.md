# V2-20 · Cửa sổ kiểm tra máng · team/V2-20 trên b3a5f13
GuideWindowPanel → GuideWindowStep → run_guide_pipeline → write_guide_body_stl → đọc lại trước khi xuất. CBCT_LPS (mm), draft, ESTIMATED, RESEARCH ONLY.
- BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md §E10, x/tech/functions.sqlite BlueSkyPlan.exe!0x140279680, 0x140b532d0 → 0x140b51fb0, 0x140b53a30, 0x140b540e0, 0x1406fbc80, 0x140b14680 và 0x140df77c0.
- Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml với 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml, cả hai có 20 wizardBlockWindowsAdding.
- OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ · Dental-CBCT-Viewer/src/core/{guideBuilder.ts,guideGeom.ts,guideValidate.ts}, Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py, DentCraft/crates/dentcraft-mesh/src/bvh.rs.
- BSR_VS_OSS: Giữ quy tắc implant_fdi và trừ hộp trên trường khoảng cách theo BSR. OSS kiểm tham số hoặc dựng vỏ và ống. IVN đo khoảng cách liên tục từ hộp đến sleeve, tính cả vành, gia cường và sai số hai mặt. VTK kiểm chéo hai mặt cắt.
- GENERALIZATION: Nắp xoay, tiếp tuyến, trục xuyên giữa hộp, STL hở, sai kích thước, khuyết mép Euler 0, đổi chiều hàm, cắt lại nếu vùng đỡ vượt mặt bên. Giữ G1–G3, chặn tấm 2,59 mm.
- REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, IMPLANTVN_DEMO_BUNDLE_DIR, Slicer 5.8.1 Qt/MRML và PythonSlicer scripts/slicer_window_check.py --read-back trên real_lower và real_upper. Pose kéo, FDI và hai mốc mô phỏng trên IOS đã ghép.

| Ca, FDI implant → đối chứng, vùng đỡ | Đáp án hoặc kích thước đặt (mm) | Đo được (mm) | Góc LPS | Thành min (mm) | Hở sleeve (mm) | Tam giác |
|---|---|---|---|---|---|---|
| Nắp giải tích xoay 23° | 4 × 3 | 4,000600 × 3,000600 | 22,999999° | 1,756979 | ≥ 3,574892 | — |
| Hở giải tích ở 0°, 23°, 90°, −41° | 1 | 1 cả 4 góc (tính trực tiếp) | — | — | 1 | — |
| real_lower, 46 → 45, 16 mm | 2 × 2 | 2,010634 × 2,042426 | 164,50487° | 2,604453 | ≥ 4,740080 | 47 876 |
| real_upper, 16 → 15, 17,5 mm | 1,5 × 1,5 | 1,500458 × 1,526197 | −6,64341° | 2,602917 | ≥ 1,443040 | 62 012 |

- Hai ca mẫu dùng một sleeve và một cửa sổ sâu danh định 12 mm, lưới 0,23 mm. Thành ≥ max(2,60 mm, 3 mm − 2 × cận lưới) = 2,601168 mm, hở sleeve ≥ 1 mm. Kéo dài cung giữ mép đỡ cũ và IOS khi đủ vùng cắt.
- VTK đo lại 2,010636 × 2,042426 và 1,500458 × 1,526196 mm, sai khác trong cận float32. Cả hai STL kín một mảnh, Euler −2, 0 cạnh biên, 0 tự giao.
- Slicer window, L5 widgets và chairside đều exit 0, 0 traceback. Hai ca chặn đè sleeve, yêu cầu thành 4 mm và thành STL thực đo dưới ngưỡng thử 3 mm, không để lại tệp bị chặn. Chairside 4 và 9 bước đều qua, audit chặn S2 trước khi duyệt S1.
- .venv chung, PYTHONPATH=$PWD, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-20/ivn/__init__.py. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
- pytest -q -n 2 --dist loadfile nhóm giao → 219 passed, 4 cảnh báo start_index cũ. Bổ sung G1–G3 và độ dày → 20 passed, 2 skipped.
- Toàn bộ tests và slicer/ImplantVN/tests cùng tùy chọn → 2 failed, 5905 passed, 46 skipped, 3 xfailed, 53 warnings in 1330.26s. Chưa đủ điều kiện merge độc lập.
- Hai lỗi tests/test_audit_a1121_22.py::test_preview_cleanup_and_no_promotion[upper/audit] tái hiện với mã gốc b3a5f13. Đối chiếu riêng bằng guide_export_panel.py từ 654e029 → 2 passed. File này thuộc V2-19, không sửa trên nhánh này.
- check_portability.py → 0 vi phạm. check_wp_gate.py --wp V2-20 --base main → OK. Chờ kiểm chéo độc lập và máy trạm Windows, chưa nghiệm thu lâm sàng.
