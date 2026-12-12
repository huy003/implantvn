# A11-29 — team/A11-29 từ 3326898, ESTIMATED / RESEARCH ONLY
- Benchmark không bật Taubin hoặc hugging. Nếp gấp ở giao bóng mở, vùng bảo vệ nhị phân ghép hai trường không liên tục, mép đáy cắt xiên và góc miệng ống bị vát khi nội suy.
- Làm trơn trường mở trong dải 3 ô, khôi phục giới hạn IOS và footprint, hợp lại ống giải tích rồi trừ lại kênh, hốc và cửa sổ. Nhánh chỉ mở vỏ cắt kênh trước khi mở. Điều hòa nội suy sát nút theo ε_float32^(1/4), giữ phân loại trong/ngoài.
- Khi bật opening, vỏ ống có bậc không lip đủ cao được gia cường ngoài theo BSP e=1,1/res (0,253 mm theo bán kính ở s=0,23). Bo hai mép bằng giãn lõi đã rút ngắn, giữ nguyên hai mặt phẳng đầu, vai và kênh. Ghi housing_inflate_mm. Cần Lead kiểm kích thước ngoài.
- Cổng T−2·tol = 2,6011679158874728 mm giữ nguyên. VTK chỉ tìm mặt ứng viên hai phía, giữ Möller, t_perp, vành, tia đo lại và fail closed A11-26. Bản không VTK dùng KD-tree.
- BSR_READ: /Users/dinhphuhuy/Desktop/blue/{x/kb/findings/R_F_bsp_guide_body_L3.md,x/kb/K9_prosthetic_mesh_dossier.md,x/tech/functions.sqlite} BSP!0x140b0f150, 0x140bbeb50 CFaceHugger, 0x1402f74e0 (nhãn UI vá lỗ), x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml.
- OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/guideBuilder.ts:169–251 và /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-mesh/src/bvh.rs:225–279.
- BSR_VS_OSS: theo BSP nới và áp lại ống, DCV hợp trước trừ sau. Làm trơn SDF và bo mép là cải tiến IVN. Giữ kiểm hình học cuối, dùng vtkStaticCellLocator tìm ứng viên theo nguyên tắc hai phía DentCraft.
- GENERALIZATION: tấm nghiêng, mặt đảo, màng, mép vuông, nút sát iso ở 3 spacing, 3 pose khóa vành hugging và 3 pose đo SDF. PythonSlicer so VTK/KD trên 5 tấm 192 mặt cả hai chiều, 0 mẫu khác.
| Đáp án giải tích | Đo được |
|---|---|
| Tấm 0,01 / 0,1116 / 2,59 / 2,601 / 2,61 mm | sai số <1e-9 mm |
| Hình trụ R=5, h=7, cung tròn mép r=1,1s | SDF tại mặt đầu, cung và thành ngoài bằng 0 ±1e-12 mm |
- VTK/KD cùng mesh, mọi mẫu trùng bit. Lower 128500 mẫu 1,41/6,56 s, upper 163902 mẫu 1,71/7,15 s. n_invalid=n_sub_eps=0.
- macOS, chưa Windows, chờ thanh tra độc lập và xác nhận chuyên gia. Không dùng lâm sàng.
- REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer scripts/bench_a11_21_guide_speed.py, pose mô phỏng, s=0,23. real_lower 27,5 s / 38496 mặt / 2,638322 mm, real_upper 21,2 s / 49036 mặt / 2,622053 mm. Hai STL xuất ngay lượt 1, kín, 1 mảnh, 0 tự cắt.
- Đọc lại STL float32 lower/upper đo 2,638246 / 2,622052 mm, diện tích nhỏ nhất 2,930e-5 / 2,597e-5 mm². VTK 1,34 / 1,62 s so với KD 5,50 / 6,97 s, chênh 0 bit. Chạy riêng final_opening=False cùng đầu vào cho 2,712305 / 2,622053 mm.
- G1–G3 PASS, pytest test_audit_a1121_22.py 22 passed, 4 xfailed (U1–U4). Nhóm body/hug/opening/ios 156 passed + 3 test sát nút chạy bổ sung, 2 skipped VTK đã gọi trực tiếp bằng PythonSlicer PASS.
- .venv chung và PythonSlicer import ivn tại /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-29/ivn/__init__.py. check_portability.py OK.
- pytest -q -n auto --dist loadfile tests slicer/ImplantVN/tests: 3336 passed, 41 skipped, 4 xfailed, 50 warnings in 539.66s. Ba test sát nút thêm sau lúc thu thập, chạy lại opening/ios/hug 82 passed, 2 skipped. check_wp_gate.py --wp A11-29 --base main OK.
