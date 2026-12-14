# V2-02 · Mão sau va chạm · chờ kiểm chéo độc lập
TRACKER_IDS: R-12-03, R-17-06, R-12-04, R-25-01 và P3-1 AUDIT_A11_39. Giữ M2 mở.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_G2_crown_bottom_L3.md, x/tech/functions.sqlite?immutable=1 BSP_CAD.dll!18024b3b0,18003d3f0,1801726e0,180108510,180049e00,18004ae70 và BSPWorker.exe!1400ecaf0. x/tools/output/inventory/unique_binaries.csv khớp SHA256 của BlueSkyPlan/BlueSkyPlan4/{BSP_CAD.dll,BSPWorker.exe} trong 01_Original_Archive-004.7z (0A36E0CD3BAC, C0CF729C7B3A), kiểm wizard.xml Position Crowns.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/contacts.rs, dentcraft-design/src/crown.rs::stitch, dentcraft-mesh/src/topology.rs và /Users/dinhphuhuy/Desktop/implant/opensource/CrownBench/evaluators.py:75–102.
BSR_VS_OSS: Giữ trạng thái tra ID và cờ riêng, nửa offset mỗi bên, bước 0,005 mm và hệ số co 0,995. BVH tam giác + khoảng cách hai chiều và winding thay dấu theo normal gần nhất. Mặt hở chỉ có khoảng cách không dấu. Khe trừ offset là phép tính vô hướng, không dựng hull GJK hoặc offset lại lưới.
Ghép hai patch có viền đơn hình sao do bên gọi chỉ định qua CollisionSettings.cervical_join, giữ bờ đáy, quét góc DentCraft. Kiểm lại manifold, khe theo đỉnh và trung điểm hai chiều, thành tại mẫu và xuyên mọi hàng xóm. Không tự chọn đường cắt. Dịch/co tính trên lưới trước ghép.
GENERALIZATION: Hộp xoay chung ba pose và xoay tương đối 10⁻⁵ rad, π/4. Một/hai ID đảo, tắt, thiếu, lưới hở, kẹp hai bên, ghép hai pose, chặn xuyên và thiếu thành chỉ xuất hiện sau ghép. Không nới G1–G3 hay ngưỡng vật liệu. Đảo toán hạng và chạy đồng thời Boolean, đảo chỉ số đỉnh/mặt decimate.
| Phantom | Đáp án | Đo |
|---|---|---|
| Hộp chạm, hở, xuyên (mm) | 0, +0,1, −0,1 | sai số <10⁻¹², nửa offset 0,1 khi tổng 0,2 |
| Đáy nghiêng 0,3 (P3-1) | bậc <0,1 mm | 0,09085 mm, đã gỡ strict xfail, giữ nguyên assertion |
| Hai hộp lồng, hợp/giao/hiệu | χ 2/2/4, mm³ 64/8/56 | đúng cả hai thứ tự tương đương, hiệu ngược rỗng báo lỗi |
| Rời, chung cạnh, chung mặt | χ4 và 16 mm³ khi hợp rời, chặn hợp tiếp tuyến | đúng, báo MeshCut khi chỉ chạm |
| Ghép 7/11 | 18 mặt, χ2, dịch 0,1 mm | đúng, thành 1,9 mm, xuyên 0, chặn lệch bờ 0,4 mm |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10, IMPLANTVN_DEMO_BUNDLE_DIR, real_lower / real_upper. ROI 41³ mask răng DentalSegmentator, 13576/13600 mặt, cắt 124/368 đoạn, decimate còn 12218/12240 mặt χ2, khoét hốc thử χ4 đảo thứ tự. Đối diện giả lấn 0,008 → dịch 0,010 mm, bờ 0, đo lại khe với mặt kiểm 0,110 mm.
Contour từ mask 36/72 → 108 mặt, χ2, khe hai chiều <4×10⁻¹⁵ mm, thành mẫu 0,59/1,04 mm, xuyên 0. Lượt 36/48 real_upper bị chặn lệch viền, tăng mật độ để giữ điểm gốc, không đổi ngưỡng. Không có viền bác sĩ.
Venv chung và PythonSlicer đều import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-02/ivn/__init__.py. Chỉ kiểm CAD nội bộ trên macOS, chưa GUI, Windows hoặc nghiệm thu lâm sàng.
pytest -q nhóm 7 file yêu cầu (kể cả tests/test_mesh_decimate.py mới) → 159 passed, 1 skipped (VTK trong venv), 4 warnings từ fixture mặt suy biến, 755,71 s. Không sửa tests/contracts.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3709 passed, 43 skipped, 54 warnings in 890.79s (0:14:50).
check_portability.py → 0 vi phạm. check_wp_gate.py --wp V2-02 --base main → OK. Chờ Lead kiểm độc lập.
