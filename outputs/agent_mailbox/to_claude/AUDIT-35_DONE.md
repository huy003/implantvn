# AUDIT-35 · Thanh tra A11-35 (53e5267) · PASS WITH FINDINGS
Chi tiết: docs/audit/AUDIT_A11_35.md. Probe: tests/test_audit_a1135.py. Không sửa code sản phẩm.
M1–M3 đã đóng. Mốc GV và khoảng lùi không sống sót qua đổi ca (test Qt giả + Slicer thật).
B2 (vừa): khảo sát không kiểm mào tìm được có ở vị trí implant; xương phía thân răng làm mất cảnh báo ổ nhổ.
B3 (vừa): khí + 1,35 × (xốp − khí) ≤ 600 thì cờ thiếu vỏ không thể bật, UI không báo.
B1 (vừa, từ A11-33): kiểm FOV chỉ thấy mặt nạ cắt ROI; ROI hụt một voxel thì vẫn trả thể tích.
B4 (nhỏ): nâng xoang lỗi sau audit thì UI ghi "Chưa khảo sát", mất cảnh báo ổ nhổ.
Advisory C1–C5: test A11-35 dùng GV xốp = GV xương nên cờ luôn bật; còn lỗi tiếng Anh khác ra UI.
Lead quyết: mở WP sửa B1–B4 (4 xfail strict đang giữ chỗ).
REAL_CASES: PythonSlicer/Slicer 5.8.1 real_lower PASS và real_upper PASS (e2e STL/PDF + probe panel/RidgeProbe, pose kéo thử).
pytest nhóm 7 tệp + probe: 245 passed, 4 xfailed. Toàn bộ: 3438 passed, 41 skipped, 7 xfailed (G1–G3 và B1–B4), 0 fail (772 s)
check_portability: 0 vi phạm. check_wp_gate --wp AUDIT-35 --base team/A11-35: OK
Chỉ kiểm kỹ thuật macOS. Chưa Windows, chưa nghiệm thu lâm sàng.
