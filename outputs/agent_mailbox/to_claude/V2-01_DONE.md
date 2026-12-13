# V2-01 · team/V2-01 · 14/12/2026 · chờ kiểm chéo độc lập
TRACKER_IDS: R-17-05, R-19-01, R33-03 (gap V2, giữ trạng thái nguồn R-34).
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K9_prosthetic_mesh_dossier.md, x/tech/functions.sqlite?immutable=1 (functions, meta_calls), x/tools/output/inventory/unique_binaries.csv, 01_Original_Archive-004.7z/BlueSkyPlan/BlueSkyPlan4/{BSPWorker.exe!140087810,BlueSkyPlan.exe!140942940/1404e5510,BSP_CAD.dll!1801f73b0}. SHA-256 khớp cả ba.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-mesh/src/{bvh.rs,fill.rs,topology.rs} 70882f9, MIT trong THIRD_PARTY.md.
BSR_VS_OSS: Giữ biên barycentric Worker, phân biệt line/ray/segment và dùng BVH kiểu DentCraft. So ba đoạn đóng tránh BC dài 0 khi hòa. PE CAD 1801fb733 → 1801fa88f → 1801fd10c truyền 0/1, quạt có thể đảo mặt ở vòng lõm. IVN cắt tai và kiểm chồng. VTK nhanh hơn BVH cho truy vấn nhỏ trên hai ca.
GENERALIZATION: tests/test_v2_01_mesh_distance_topology.py độc lập, 3 seed × 861 cặp và 135 phép giao so vét cạn, thử thêm 2.000 đoạn xiên. 480 khoảng cách qua 24 phép cứng sai tối đa 4,27e-14 mm.
| Phantom | Chuẩn | Đo |
|---|---|---|
| R-19 | 36 × 1 và 3 × √3,25 mm | Trước 6/39 NaN + 6 lỗi min, sau 39/39 cả hai API |
| C lõm 8 đỉnh | 10 mm², 20 mm³ | Quạt 18,5 mm² và 7 cặp chồng, cắt tai/DP đúng 6 mặt mỗi nắp, 0 cặp |
| Hai tứ diện chung đỉnh | 0 cạnh biên, 1 đỉnh thắt | 0/1, chặn IOS và offset |
| G1–G3 | 1 cặp gần phẳng, 0 cặp mới gốc–gốc, 2,59 < 2,60 mm | 15/15 đạt trong test_audit_a1121_22.py |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10, VTK 9.2, IMPLANTVN_DEMO_BUNDLE_DIR tại chỗ. prepare A11-21 → close_research_scan trên real_lower 160720 mặt/17,934 s và real_upper 94592 mặt/13,335 s. Mỗi ca 0 biên, 0 thắt, 0 tự giao mới, 32/32 tia trúng mặt đích, VTK/BVH/NumPy cùng 0 cặp cắt trong mẫu.
Benchmark và nguồn bổ sung tại docs/research/EXHAUST_GAP_BACKLOG.md §V2-01. Số ứng viên đồng phẳng khác do chia hộp. VTK đếm nút mẫu vì locator không công bố số cặp nội bộ.
PYTHONPATH=$PWD, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-01/ivn/__init__.py ở cả hai runtime.
pytest -q nhóm 6 file yêu cầu đạt 138 passed, 5 skipped trong .venv và 143 passed, 1 skipped trong PythonSlicer.
ESTIMATED, chỉ thử kỹ thuật trên macOS. Chưa nghiệm thu Windows, lâm sàng hay kiểm chéo bởi Lead.
python -m pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3488 passed, 43 skipped, 5 xfailed, 54 warnings in 595.40s (0:09:55).
python3 scripts/check_portability.py → 0 vi phạm. python3 scripts/check_wp_gate.py --wp V2-01 --base main → OK.
