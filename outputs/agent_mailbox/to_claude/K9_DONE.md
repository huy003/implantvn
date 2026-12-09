# K9_DONE - xử lý mesh (synthetic, chưa chạy ca thật/Windows)
- Mới: `ivn/mesh_ops.py` (numpy/scipy), `tests/test_mesh_ops.py` (35 test), `scripts/bench_mesh_ops.py`, `docs/knowledge/K9.md`; sửa ghi chú sai trong `docs/knowledge/K3.md`.
- Hàm: mesh_topology_report, remove_small_components, taubin_smooth (uniform/cotangent, kiểm 0<lam<-mu), fill_small_holes (Liepa DP, đánh dấu mặt vá).
- Không sửa reg/bite/crown/mesh_qc/mesh_io. Mọi tham số hình học bắt buộc, không ngưỡng lâm sàng.
- Đáp án giải tích: Euler/genus icosphere & torus, thể tích icosahedron, octahedron/icosahedron Taubin (1e-13), chu vi lỗ ngũ giác, Taubin co thể tích < 20% so với Laplacian.
- Benchmark 328k mặt: topology 0.44 s, Taubin 10 vòng 0.69 s, remove components 0.47 s.
- BSR: tham số Taubin/vùng nhỏ KHÔNG xác minh được (không có literal); không triển khai decimation/boolean/offset/remesh (lý do trong K9.md).
- Lead nên duyệt: lựa chọn cắt trọng số cotangent âm, và định nghĩa thành phần theo cạnh chung.
