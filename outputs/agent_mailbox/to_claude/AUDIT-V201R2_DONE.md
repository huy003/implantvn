VERDICT: PASS
AUDIT-V201R2 · tái thanh tra độc lập team/V2-01 tại 1199cac · nhánh team/AUDIT-V201R2 · không sửa code sản phẩm.
IMPORT_CHECK: import ivn trỏ /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V201R2/ivn/__init__.py ở cả .venv và PythonSlicer.
DIFF_CHECK: git diff team/AUDIT-V201R..HEAD -- tests/test_audit_v201r.py chỉ bỏ 2 decorator xfail (3 ca F3R), giữ nguyên 100% assertion.
F3R_PROBE (.venv & PythonSlicer): dời 100..5000 mm đạt 900/900; lệch 1e-12..1e-10 mm đạt 540/540; lệch 1e-9 mm 161/180 ok, 19 chặn đúng lỗi thành tự cắt (ref_clean=0).
FLOAT32_WALLS: float32 chia 10 dời 0..5000 mm (420 ca) chấp nhận 0 lưới tự cắt; ngũ giác xoắn float32/64 bị chặn; sao vênh Z 40/40 đạt 0 tự cắt.
F1_F2_F4_G1_G3: concave L/U dời 500 mm (NumPy+DP) 40/40; F1 dời 1e5 mm sai max 8,882e-16 mm; test_audit_v201 + test_audit_a1121_22 đạt.
PYTEST (.venv, -n 1, 10 file V2-01 + audit_a1121_22): 204 passed, 5 skipped in 58.03s (0 xfailed; không chạy full suite theo chỉ dẫn).
REAL_CASES (PythonSlicer UTF-8, bench_a11_21_guide_speed.py 0,23 mm, ESTIMATED/RESEARCH ONLY):
- Default: real_lower 38.496 tris, kín, 1 mảnh, 0 tự cắt, 2,6383 mm (30,0 s); real_upper 49.036 tris, kín, 1 mảnh, 0 tự cắt, 2,6221 mm (24,4 s).
- Forced NumPy: real_lower 38.496 tris, kín, 1 mảnh, 0 tự cắt, 2,6383 mm (29,0 s); real_upper 49.036 tris, kín, 1 mảnh, 0 tự cắt, 2,6221 mm (24,1 s).
GATES: check_portability.py -> 0 vi phạm; check_wp_gate.py --wp AUDIT-V201R2 --base team/V2-01 -> OK.
REPORT: docs/audit/AUDIT_V201R2.md.
