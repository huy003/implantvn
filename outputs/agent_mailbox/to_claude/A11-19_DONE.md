# A11-19 — Kiểm định mão và xương
- `ivn/crown_eval.py` đo tỷ lệ và cụm tiếp xúc, xuyên thấu hai chiều, khe bờ và bề dày từ mẫu thành. CrownBench là nguồn tham chiếu chỉ số.
- `ivn/bone_audit.py` đánh dấu thiếu vỏ ổ nhổ, từ chối RBH/chiều cao theo mask xoang cắt FOV và tính p95 inward theo cấu trúc. Ghi công MIT `4934dc0`.
- `docs/knowledge/K27_oss_eval.md` ghi đối chiếu BSR/OSS, dòng nguồn và bảng đáp án giải tích.
- `.venv/bin/python -m pytest -q -n 2 tests/test_crown_eval.py tests/test_bone_audit.py tests/test_crown_tibase.py` → `29 passed, 1 skipped in 140.61s (0:02:20)`.
- `.venv/bin/python scripts/check_portability.py` → `OK: 0 portability violations found.`
- Benchmark `--research-only --synthetic` đo mão Ti-base 355.046 mặt, tỷ lệ 4/25, khe TB 0,0325 mm, xoang chạm `k_min`, p95 kênh 1,0 mm và độ lõm ổ 2,5 mm. Bộ giả lập NPZ qua cả hai bí danh.
- `real_lower` và `real_upper` là bundle được ghi nhận dùng nội bộ. Chưa xác nhận nguồn công khai, do đó chưa có kết quả benchmark trên hai bundle.
- `.venv/bin/python -m pytest -q -n 2` → `2917 passed, 32 skipped, 44 warnings in 1210.00s (0:20:09)` (cảnh báo deprecation của pydicom).
- TIẾP: Lead review và xác minh dữ liệu đủ điều kiện cho benchmark thật theo K27.
