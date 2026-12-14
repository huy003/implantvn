# V2-01 · team/V2-01 · 14/12/2026 · sửa F1–F4 sau AUDIT-V201, chờ kiểm lại
TRACKER_IDS: R-17-05, R-19-01, R33-03 (gap V2, giữ trạng thái nguồn R-34).
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K9_prosthetic_mesh_dossier.md, x/tech/functions.sqlite?immutable=1 (functions, meta_calls), x/tools/output/inventory/unique_binaries.csv, 01_Original_Archive-004.7z/BlueSkyPlan/BlueSkyPlan4/{BSPWorker.exe!140087810,BlueSkyPlan.exe!140942940/1404e5510,BSP_CAD.dll!1801f73b0}. SHA-256 khớp cả ba.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-mesh/src/{bvh.rs,fill.rs,topology.rs} 70882f9, MIT trong THIRD_PARTY.md.
BSR_VS_OSS: Giữ biên tia Worker và ba đoạn đóng kiểu DentCraft. So tích có hướng với 64 ε theo cạnh để xử lý sai số xoay mà phép so đúng 0 bỏ sót. Quạt BSR cần kiểm hướng, vòng lõm dùng cắt tai. DP ưu tiên tam giác nhỏ nhất có diện tích lớn hơn khi tổng diện tích hòa trong sai số.
GENERALIZATION: Audit 4b9347e tái hiện 14 xfail trên 29acadc. Sau sửa đạt 26/26 với --runxfail rồi chỉ bỏ 6 decorator cho 14 ca. Unit test thêm 4.096 hướng × 6 hoán vị, tam giác mỏng 1:10¹⁰ và mặt sụp sau làm tròn float32 như guide_body._n_self_int.
| Phantom | Chuẩn | Đo |
|---|---|---|
| F1 | Đoạn xoay, oracle hữu tỉ | 3 API × 3.200 tư thế mỗi runtime, sai tối đa 1,78e-15 mm. Thêm 6 × 3.000 ca sai tối đa 2,79e-14 mm |
| F2 | Mặt sụp cạnh hai mặt cắt nhau | Giữ đúng cặp [1,2] ở NumPy/BVH/VTK. F rỗng trả (0,0) khi đếm, MeshOpsError khi vá và IOSCloseError khi đóng |
| F3–F4 | Chữ nhật 16 đỉnh và lục giác lệch 1e-9 mm, thể tích 16 và 24,000000008 mm³ | NumPy và DP đều 60/60 mỗi hình trên cả hai runtime, kín, đúng hướng, 0 tự cắt kể cả check_patch |
| R-17-05, R-19, R33-03 | Biên tia hữu tỉ, 39 hoán vị, U/L/sao, hai vỏ chung đỉnh | Đạt các bài hồi quy, chặn đỉnh thắt |
| G1–G3 | 1 cặp gần phẳng, 0 cặp mới gốc–gốc, 2,59 < 2,60 mm | 15/15 đạt trong test_audit_a1121_22.py |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer scripts/bench_a11_21_guide_speed.py, IMPLANTVN_DEMO_BUNDLE_DIR tại chỗ, 0,23 mm. real_lower 38.496 tam giác, 2,6383 mm, 42,6 s. real_upper 49.036 tam giác, 2,6221 mm, 31,9 s. Cả hai EXPORTED, kín, 1 thành phần, 0 tự cắt.
Khi ép khâu đóng IOS dùng NumPy, cùng số mặt, độ dày, trạng thái kín và tự cắt ở cả hai ca. Thời gian lần lượt 31,9 s và 25,9 s.
PYTHONPATH=$PWD, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-01/ivn/__init__.py ở cả hai runtime.
pytest -q 7 file (v2_01_mesh_distance_topology, mesh_offset, mesh_offset_iso, ios_close, mesh_ops, mesh_qc_extra, audit_v201) đạt .venv 167 passed, 5 skipped và PythonSlicer 173 passed, 1 skipped. Không xfail.
Bổ sung PythonSlicer mesh_io, audit_a1121_22 và a1120_opening_crop đạt 53/53 ở chế độ headless. Ba bài UI ngoài nhóm chính cần tắt module qt thiếu QWidget/QGroupBox trong PythonSlicer.
ESTIMATED, chỉ thử kỹ thuật trên macOS. Chưa nghiệm thu Windows, UI thủ công, lâm sàng hay kiểm chéo sau sửa.
python -m pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3517 passed, 43 skipped, 5 xfailed, 54 warnings in 578.98s. Năm xfail có sẵn ở test_audit_a1131.py.
python scripts/check_portability.py → 0 vi phạm. python scripts/check_wp_gate.py --wp V2-01 --base main → OK.
