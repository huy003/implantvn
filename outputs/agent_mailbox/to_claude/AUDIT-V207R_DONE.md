VERDICT: PASS — AUDIT-V207R cho team/V2-07 3a3cf5d. P0: 0, P1: 0. Ghi chú không chặn: 1 P2 (có từ trước), 1 P3.
WORKTREE: implantvn-team-wt/AUDIT-V207R (team/AUDIT-V207R). Không sửa ivn/, slicer/, config/, tracker.
IVN_PATH: .venv (3.14.6) và PythonSlicer 3.9.10 đều in .../AUDIT-V207R/ivn/__init__.py.
DIFF_TEST: tests/test_audit_v207.py chỉ bỏ 3 decorator xfail (4 ca), assertion giữ nguyên.
P1_1: cạnh 0,8/4 mm xoay, đảo, cutoff: sai ≤1,5e-15; đáy kín dựng được cả hai cỡ (4 mm cần spacing 0,03 hoặc tol 0,03).
P1_2: gấp 3D lá cách 0,5 đến 1e-7 mm, 48 lượt: w=1 sai ≤2,3e-15; hai vòng phẳng nhiễu 540 lượt không dưới cận Euclid quá 7,1e-15.
P2_1: waxup 5/7/8/11/32 ±X/Y/Z: hòa giữ 0 ở điểm lệch gốc, lệch 1e-9 chọn 1.
P2_NOTE: KS vẫn có thể hụt so với trắc địa nội tại trên lưới gấp (0,26 mm ở bước 1 mm, 0,038 ở 0,125; trụ trơn ≤0,0011). Gốc 85ac4be tệ hơn; so 7cc3d1f thêm tối đa 0,053 mm ở 29/900 ca gấp.
P3_NOTE: γ7 không giữ hòa khi điểm quanh gốc quay khứ hồi kèm tịnh tiến ≥60 mm; chỉ ảnh hưởng ID chẩn đoán.
V2_02_INTACT: git diff 85ac4be..HEAD -- ivn/crown.py ivn/crown_eval.py config/ tests/contracts rỗng; G1–G3, hash K23, chặn clean giữ nguyên.
REAL_CASES: PythonSlicer UTF-8, real_lower 4/5 và real_upper 5/6 cửa sổ ROI răng kín 1 mảnh χ=2, ESTIMATED; tự cắt 0 cặp (đo 1 cửa sổ mỗi ca). 2 ca từ chối giống 7cc3d1f; 9 cửa sổ trùng số liệu bản cũ, upper 0,5 chưa so.
BSR_READ: không đọc lại (diff không đổi công thức BSR). OSS_READ: không đọc lại.
TESTS_VENV: -n 2 nhóm v2_07/v2_02/audit_v202*/audit_v207/prosthetic_step: 260 passed, 4 skipped, 1 xfailed.
TESTS_SLICER: pytest 8.4.2 (cài thư mục tạm) v2_07 + audit_v207: 64 passed. Không chạy full suite.
GATES: check_portability.py OK; check_wp_gate.py --wp AUDIT-V207R --base team/V2-07 OK.
OPEN: Lead cập nhật independent_review cho R-12-02, R-17-07; chưa nghiệm thu máy trạm/lâm sàng.
REPORT: docs/audit/AUDIT_V207R.md.
