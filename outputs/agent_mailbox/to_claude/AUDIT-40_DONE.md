# AUDIT-40 · team/AUDIT-40 từ team/A11-40 (2ad2df3) · PASS WITH FINDINGS
Không mục nào chặn merge. Không sửa code sản phẩm. Chi tiết: docs/audit/AUDIT_A11_40.md.
E1 PASS: bật/tắt nâng xoang giữ nguyên RBH tham khảo, độ nhô, protrusion_error.
E2 PASS trong phạm vi: hầm ra biên 1–5 voxel bị chặn; cổ 1×1/2×2 ESTIMATED + RBH UNKNOWN; cổ 3×3 bị chặn.
E3 PASS cho ổ hẹp hơn đĩa dò (3–4 mm sâu).
F1 (trung bình): ngưỡng "hẹp" là ≤2 voxel, đổi theo cỡ voxel (0,4 mm trên lưới 0,2 mm).
F2 (thấp): hạt sát vách làm cảnh báo đổi thành chặn (fail closed).
F3 (trung bình, có từ trước): ổ bán kính ≥2,5 mm không có cảnh báo ổ nhổ/khoảng rỗng, mô phỏng vẫn chạy. Nên mở WP.
pytest nhóm 9 tệp + test_audit_a1140.py: 416 passed, 5 xfailed (F1–F3). test_sinus_lift_extra.py: 23 passed.
Portability 0 vi phạm. PythonSlicer e2e real_lower/real_upper PASS; probe xoang bật/tắt không lệch số đo, không hốc nào nâng.
Chưa kiểm Windows, chưa nghiệm thu lâm sàng, không chạy full suite.
