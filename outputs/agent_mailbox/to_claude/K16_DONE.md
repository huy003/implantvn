# K16_DONE - đối chiếu R-B (registration + an toàn) BSR <-> ImplantVN
Nhánh `wp/K16`. Chi tiết: `docs/knowledge/K16.md`.
- Đối chiếu A (an toàn): GIỮ toàn bộ. ImplantVN (nón cụt GJK, cận dưới canal, mũi khoan) bảo thủ hơn capsule BSR. Điểm BSR có mà ta thiếu ("angle check distance", điều kiện n1.z*n2.z>0) chỉ làm vi phạm ít đi -> KHÔNG triển khai (fail-closed); giá trị quan sát 3.0mm/15deg/100mm/2.0mm chỉ ghi tài liệu.
- Đối chiếu B (registration): THÊM `ivn/reg_init_triplet.py` (khởi tạo bộ ba không landmark, `BlueSkyPlan.exe!0x140b888c0/0x141a2cf60/0x140b88580`, L3) và `ivn/reg_metrics.py` (mean/RMS/max/min/tỉ lệ khớp, `0x140939380`). GIỮ ICP point-to-plane Tukey (sau khởi tạo đúng TRE 0.00/0.02 mm: GICP không có dư địa). Không đổi trích bề mặt CBCT (hằng số gắn thang CT BSR, cần dữ liệu thật).
- Benchmark `scripts/bench_k16_reg.py` (phantom, 4 seed/ô): ICP hiện tại từ lệch 30-180 deg: 0-50% đúng; +triplet: 100% (sạch), 75% (nhiễu 0.15mm + 15% ngoại lai). ~0.6-2.4 s.
- reg.py/safety/multi_implant/planner KHÔNG sửa; hành vi mặc định bit-identical (test). Module chỉ trả ứng viên tư thế, không tạo passed.
- Test: tests/test_reg_init_triplet.py (7), toàn suite 1976 passed 0 failed; portability 0 vi phạm. Đã áp dụng R_B_verification: capsule BSR KHÔNG bảo thủ ở ca song song (test mô phỏng công thức giải mã, không chạy BlueSky).
- Việc chờ Lead: (1) có nối triplet vào register_ios_to_cbct không (cổng hiện cần landmark; tư thế không landmark KHÔNG được passed nếu chưa quyết); (3) benchmark nhỏ (4 seed, 1 phantom), chưa thử phủ một phần/dữ liệu thật.

## Sửa theo audit K16R (CHANGES-REQUESTED -> đã xử lý)
- `ok` fail-closed: min_inlier_fraction + cờ ambiguous (hạng 2 khác xa, điểm sát) + mirror_competes; suy biến/tol vô nghĩa/n_keypoints>120 bị từ chối; candidates rỗng khi not ok. Tham số ngưỡng đều bắt buộc.
- Benchmark làm lại: 12 bài toán độc lập/kịch bản, thêm phủ một phần + elip đối xứng; 0 false-ok / 48; nhiễu nặng bị từ chối (ok=False). Số cũ "100% đúng" bị thay thế.
- Test song song tính phía BSR bằng hàm mô phỏng công thức đã giải mã.
