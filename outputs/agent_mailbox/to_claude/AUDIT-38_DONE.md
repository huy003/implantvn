# AUDIT-38 · thanh tra `team/A11-38` `b0e4f2e` · RESEARCH ONLY · 14/12/2026
Kết luận: **FAIL** (do P1). Chi tiết: `docs/audit/AUDIT_A11_38.md`; probe: `tests/test_audit_a1138.py`.
- **P1 (chặn, hồi quy):** resolver không profile dời viền nghiêng/mép vát 0,026–0,425 mm mà báo `max_margin_displacement_mm=0`; A11-36 raise. Do viền chỉ được đo trên đỉnh đã khoá.
- P2 (UI, fail-closed, mới): click một điểm từ chối oan tiết diện gần vuông và bậc 0,6 mm (A11-36 đúng).
- P3: nhiễu 0,04 mm bị từ chối nhiều hơn. P4: `bsr_params` hố 3,0 mm còn vòng sai 0,6–0,82 mm.
- Đạt trên preset: N2 (từ thành 0,3/0,5), N3, N4, M3; đáy phẳng nghiêng kín không dịch.
- Resolver chưa nối pipeline/UI; phần `ivn/margin_line.py` có thể nhận riêng kèm ghi chú P2.
REAL_CASES: PythonSlicer UTF-8, real_lower + real_upper (mask răng). Không cắt: lower giải 0,010 mm, đáy 0; upper raise displacement limit. Cắt nghiêng nhân tạo (độ dốc 0,3/0,8): vùng quanh mặt cắt dịch 0,010 mm, báo 0 ở cả hai ca.
Test: 8 file có sẵn 216 passed; probe mới 88 passed, 8 xfailed strict; portability 0 vi phạm. Không chạy full suite, GUI, Windows, lâm sàng. Không mở lại BSR/OSS. `tests/test_a1138_crown.py` không tồn tại.
