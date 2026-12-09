# K6_DONE — tinh chỉnh liên tục sau lưới (synthetic)
- Nhánh wp/K6. File mới: `ivn/plan_refine.py`, `tests/test_plan_refine.py`, `scripts/bench_k6_refine.py`, `docs/knowledge/K6.md`. Không sửa `ivn/planner.py`.
- BSR: auto-placement = khởi đầu từ điểm gần nhất trên lưới xương + VNS 6 biến (3 vị trí, 2 góc, bán kính) trên mục tiêu voxel-mật độ có trọng số (đã ghi coverage, 14 hàm).
- Cải tiến: pattern search tất định, opt-in, maximin độ dư (ngưỡng bắt buộc từ người duyệt), hộp offset/nghiêng cứng, gọi lại planner mỗi lần đo (parity R1), seed được đối chiếu.
- Trước/sau R46: min_bone_wall 0.375 → 0.625 mm, canal 4.60 → 4.60, 132 đánh giá ~6 s/2 seed.
- Fail closed: metric None/NaN/bool/cờ va chạm ⇒ điểm bị loại; seed lạ ⇒ RefineError; sau K6R: không xấu hơn seed về an toàn (collision_* và clearance/thành xương tối thiểu/RBH đo được không giảm, trừ sàn tuyệt đối do người duyệt cấp), SlackTerm chỉ metric mm 'lớn hơn tốt hơn', gộp ứng viên trùng pose.
- Test: 15 test mới; planner/hardening/e2e giữ nguyên (xem pytest). Synthetic, chưa Windows/ca thật.
- Rủi ro: tối ưu cục bộ; tốc độ trên ca thật chưa đo; có thể đánh đổi góc phục hình (tham số max_tilt_deg do người duyệt).
