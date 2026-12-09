# K9R - basic review (Haiku) - VERDICT: PASS
- Phạm vi: chỉ 6 file (mesh_ops.py, test_mesh_ops.py, bench_mesh_ops.py, K9.md, K3.md 1 dòng, K9_DONE.md). Không file ngoài phạm vi.
- Test: test_mesh_ops + test_mesh_io 41 passed; test_crown_extra + test_guide + test_mesh_io 46 passed.
- check_portability ivn/mesh_ops.py: 0 vi phạm. ast.parse feature_version=(3,9): OK.
- Luật: import chỉ numpy/scipy/ivn.mesh_qc. Không ngưỡng lâm sàng mặc định (lam, mu, iterations, min_faces/min_area, max_boundary_edges bắt buộc). Input lỗi raise MeshOpsError. Mặt vá có new_face_mask.
- Probe (scratchpad k9_check): cube Euler 2, thể tích 1, closed manifold; xóa 1 tam giác -> 1 vòng 3 cạnh, chu vi = chu vi tam giác (3.4142); vá -> kín lại, thể tích 1, 1 mặt vá được đánh dấu; Taubin (0.5,-0.4), (-0.5,-0.53), (0.5,0.5), (0.5,-0.5) đều raise; NaN V và chỉ số ngoài phạm vi raise.
- K9.md đủ 7 mục; có DOI cho Taubin 1995, Desbrun 1999, Liepa 2003 (và Meyer 2003, Zhang & Chen 2001).
- K3 claim về write_stl_binary đã kiểm: có trong ivn/mesh_io.py.
- Ghi chú không chặn: mặc định area_tol_mm2=0.0, weights="uniform", clamp_negative_weights=True là tham số số học/thuật toán, không phải ngưỡng lâm sàng.
- Giới hạn: chỉ review cơ bản, không đọc hết thuật toán DP/boundary trace từng dòng; kết quả synthetic.
