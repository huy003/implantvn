# AUDIT-V208R · VERDICT: PASS (P0 0 · P1 0 · P2 2) · đối tượng team/V2-08 d9e9cea
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/tech/functions.sqlite BlueSkyPlan.exe_7427C8405226!140b09d30 (lọc điểm-vector theo khoảng cách, không ép điểm đuôi).
OSS_READ: ~/Desktop/implant/opensource/DentCraft/crates/dentcraft-mesh/src/decimate.rs (candidate, run: locked, chặn lật pháp tuyến).
BSR_VS_OSS: Giữ điểm đuôi là khác biệt IVN so BSR, chỉ bật cho đường nướu. Khóa đỉnh lâu dài + xét lại lân cận khi co khớp cách DentCraft.
GENERALIZATION: oracle Fraction fuzz 36 tổ hợp x 1500; quét 451 pose x tỷ lệ; 509 cung nướu ngẫu nhiên; nếp 44,9-89,9 độ; icosphere giữ 90-10%.
P1-1 đã sửa: float64 0 sai lệch ở ca chung đỉnh/cạnh; 0 bỏ lọt giao mới so 73459bb. P2-1, P2-2 đóng. P2-4 đóng phần ngưỡng.
P2 còn mở: P2-3 chưa nối Slicer UI (cần việc riêng); P2-4b hug trên ca thật gần như không dịch (<0,0005 mm).
P3: nếp cách <=1e-7 mm chỉ còn tầng STL bắt; Möller lọt giao cỡ làm tròn (có sẵn từ 73459bb). Ca thật giảm 50/25% bị chặn fail-closed.
REAL_CASES: PythonSlicer UTF-8, real_lower và real_upper. Đường UI 90 lượt mỗi bản trùng 73459bb 90/90 (7 pose thợ: 29 đạt, 13 chặn); luồng nướu gợi ý/sửa tay đạt, STL 0 tự giao.
Test: nhóm V2-08/04/07 + audit + guide* 555 passed, 4 skipped, 2 xfailed; test_audit_v208 185 passed (đã gỡ 3 xfail); check_portability 0 vi phạm.
Chi tiết: docs/audit/AUDIT_V208R.md. Không sửa mã sản phẩm, không push. Chưa chạy Windows, chưa nghiệm thu lâm sàng.
