# V2-01 · team/V2-01 · 14/12/2026 · F3R sau AUDIT-V201R 958ea24 · chờ kiểm chéo
TRACKER_IDS: R-17-05, R-19-01, R33-03 (gap V2, giữ trạng thái nguồn R-34).
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K9_prosthetic_mesh_dossier.md, x/tech/functions.sqlite?immutable=1 (functions, meta_calls), x/tools/output/inventory/unique_binaries.csv, 01_Original_Archive-004.7z/BlueSkyPlan/BlueSkyPlan4/{BSPWorker.exe!140087810,BlueSkyPlan.exe!140942940/1404e5510,BSP_CAD.dll!1801f73b0/1805283f0,wizard.xml,CNNRuntime/models/models.xml}.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-mesh/src/{bvh.rs,fill.rs,topology.rs} 70882f9, MIT trong THIRD_PARTY.md.
BSR_VS_OSS: Giữ quạt n mặt của BSR nếu mọi tam giác có diện tích chiếu dương, nếu không thì cắt tai theo hướng như DentCraft. Bỏ thử lồi cục bộ vì dấu đổi khi dời biên thẳng hàng. Giữ kiểm vòng tự cắt và kiểm chồng cả trên mặt gốc sát biên.
GENERALIZATION: Trên e9aeff9, --runxfail tái hiện 12/30, 13/30, 16/30 lần từ chối ở 100 mm, 500 mm, lệch 1e-12 mm. Sau sửa 0/90. Chỉ gỡ 2 decorator cho 3 ca, giữ toàn bộ assertion của hai audit.
| Phantom | Chuẩn | Đo |
|---|---|---|
| F3R float64, seed 17 | 1 × 0,5 × 0,5 mm chia 4/10, dời 100/200/500 mm, thể tích 0,25 mm³. 4 × 2 × 2 mm chia 6, lệch 1e-12/1e-10 mm, thể tích 16 mm³ | 8 × 60/60 trên mỗi runtime, sai số tương đối ≤ 1e-6, kín, đúng hướng, 0 tự cắt kể cả check_patch |
| F3R float32, chia 10 | 0 lưới tự cắt được nhận | Cả hai runtime nhận 25/60 tại gốc, từ chối 35 gồm 5 có cặp mặt gốc bị bỏ sót nếu chỉ kiểm quạt. Dời 10/50/100/500 mm đạt 240/240. Hai vòng ngũ giác xoắn có thành cắt nhau bị chặn |
| F1 tại e9aeff9 | Đoạn xoay, oracle hữu tỉ | 3 API × 3.200 tư thế mỗi runtime, sai tối đa 1,78e-15 mm. Thêm 6 × 3.000 ca sai tối đa 2,79e-14 mm |
| F2 | Mặt sụp cạnh hai mặt cắt nhau | Giữ đúng cặp [1,2] ở NumPy/BVH/VTK. F rỗng trả (0,0) khi đếm, MeshOpsError khi vá và IOSCloseError khi đóng |
| F3–F4 tại e9aeff9 | Chữ nhật 16 đỉnh và lục giác lệch 1e-9 mm, thể tích 16 và 24,000000008 mm³ | NumPy và DP đều 60/60 mỗi hình trên cả hai runtime, kín, đúng hướng, 0 tự cắt kể cả check_patch |
| R-17-05, R-19, R33-03 | Biên tia hữu tỉ, 39 hoán vị, U/L/sao, hai vỏ chung đỉnh | Đạt các bài hồi quy, chặn đỉnh thắt |
| G1–G3 | 1 cặp gần phẳng, 0 cặp mới gốc–gốc, 2,59 < 2,60 mm | 15/15 đạt trong test_audit_a1121_22.py (26 passed cả file) |

PYTHONPATH=$PWD, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-01/ivn/__init__.py ở cả hai runtime.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer scripts/bench_a11_21_guide_speed.py, IMPLANTVN_DEMO_BUNDLE_DIR tại chỗ, 0,23 mm. Mặc định và ép NumPy đều EXPORTED, kín, 1 thành phần, 0 tự cắt. real_lower 38.496 tam giác, 2,6383 mm. real_upper 49.036 tam giác, 2,6221 mm.
Thời gian mặc định / ép NumPy khi chạy đồng thời với pytest trên máy tải cao, real_lower 121,3 / 201,4 s và real_upper 114,1 / 175,3 s.
pytest -q 9 file (v2_01_mesh_distance_topology, mesh_offset, mesh_offset_iso, ios_close, mesh_ops, mesh_qc_extra, mesh_io, audit_v201, audit_v201r) đạt .venv 178 passed, 5 skipped và PythonSlicer 184 passed, 1 skipped. 0 xfail.
Lượt đầu và lần chạy riêng test_run_demo.py trên máy tải cao gặp timeout CLI 120 s. Giữ nguyên giới hạn và mã demo, chạy lại toàn bộ với BLAS/OMP 1 luồng mỗi worker khi tải giảm.
python -m pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3522 passed, 43 skipped, 5 xfailed, 54 warnings in 1136.38s. Năm xfail có sẵn ở test_audit_a1131.py.
python scripts/check_portability.py → 0 vi phạm. python scripts/check_wp_gate.py --wp V2-01 --base main → OK.
ESTIMATED, chỉ thử kỹ thuật trên macOS. Chưa nghiệm thu Windows, UI thủ công, lâm sàng hay kiểm chéo sau sửa.
