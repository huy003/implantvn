# AUDIT-36 · thanh tra `team/A11-36` `667c50a` · RESEARCH ONLY · 14/12/2026
Kết luận: **PASS WITH FINDINGS**. Chi tiết: `docs/audit/AUDIT_A11_36.md`; probe: `tests/test_audit_a1136.py`.
- Đạt: M1 (lỗ giữa, trục lệch ≤5°), M4 48/48 phương vị, M2, M3 trên real_lower/real_upper (≤0,07 s).
- **N1 (hồi quy, sửa trước khi nối resolver):** không profile, lưới cong/nhiễu 2 µm bị khoá ~96% → raise; `real_upper` trước giải được.
- N1b: mẫu trần intaglio khoá cả vùng tiếp xúc bên.
- N2 (UI, fail-closed): thành trục 0,6 mm, click đúng bờ vai bị từ chối.
- N3 (UI): nhiễu 0,04 mm trả vòng sai tới 1,09 mm (bản cũ raise).
- N4 (UI): hố nhai sâu 2,5 mm trả góc lõm lệch 1 mm.
REAL_CASES: PythonSlicer UTF-8, real_lower + real_upper, hình học ROI dựng có kiểm soát; margin trên răng nguyên 8/8 fail-closed, không có đáp án đường biên.
Test: 7 file yêu cầu 146 passed; probe mới 49 passed, 5 xfailed; portability OK. Không chạy full suite, GUI, Windows, lâm sàng. Không mở lại BSR.
