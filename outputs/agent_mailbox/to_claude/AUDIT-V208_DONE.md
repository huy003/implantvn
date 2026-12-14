# AUDIT-V208 · VERDICT: FAIL (P0 0 · P1 1 · P2 4) · đối tượng team/V2-08 f4f463e
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/tech/functions.sqlite BlueSkyPlan.exe_7427C8405226!140b09d30 (lọc điểm-vector), 140b585d0 (ngưỡng số mặt).
OSS_READ: ~/Desktop/implant/opensource/DentCraft/crates/dentcraft-mesh/src/topology.rs, DentCraft/crates/dentcraft-design/src/margin_smooth.rs, Dental-CBCT-Viewer/src/core/guideBuilder.ts (chỉ tra tên hàm).
BSR_VS_OSS: R-27-02 khớp BSR; guideBuilder.ts không có logic FDI như DONE V2-08 ngụ ý.
P1-1: cổng block_out mới báo tự cắt giả trên tam giác phẳng chung một đỉnh. 4/29 lần dựng run_guide_from_pose đạt ở 73459bb bị chặn ở f4f463e (đều real_lower).
P2-1 đường nướu dày bị từ chối. P2-2 giảm mặt kẹt ~69 %. P2-3 chưa nối Slicer UI. P2-4 hug trên ca thật gần như không dịch, ngưỡng nếp 90° không nguồn.
REAL_CASES: PythonSlicer 3.9.10 UTF-8, real_lower và real_upper: A/B 48 lần dựng mỗi bản + luồng gợi ý/sửa tay của V2-08; chi tiết trong docs/audit/AUDIT_V208.md.
Test: hồi quy 322 passed, 4 skipped, 2 xfailed; tests/test_audit_v208.py 57 passed, 3 xfailed; check_portability 0 vi phạm.
Đề nghị: trả V2-08 sửa P1-1 rồi kiểm lại. Không sửa mã sản phẩm, không push.
