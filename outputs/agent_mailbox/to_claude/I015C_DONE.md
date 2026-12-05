# I015C DONE — Carbon pre-review A8-01 / I015 (`wp/A8-01`)
- Verdict: **PASS** · Model tier: `pro` (Carbon role) · Verified commit: `8fd217c` · Mức kiểm chứng: **synthetic/unit**.
- Đã kiểm tra `scripts/ekb_report.py` (516 dòng), `tests/test_ekb_report.py` (795 dòng) và chạy thử CLI trên kho synthetic tạm:
  - Ngưỡng so khớp: `--tolerance` bắt buộc, không giá trị mặc định; `PlanTolerance` kiểm `approved_by` qua `config/reviewers.json` + AI denylist; chặn `NaN`/`Infinity`/khóa trùng.
  - Hiển thị `None`: luôn in `"—"` trên cả bảng tóm tắt tiếng Việt và `corrections.csv` (đã test kho rỗng + trường `None`), không bao giờ thay bằng `0` hay `0.0`.
  - Fail-closed: `load_verified_kb()` kiểm tồn tại file và gọi `kb.verify()` trước tiên; kho thiếu/hỏng/sửa tay thoát mã `!= 0` trước khi tạo `--out` hay ghi file.
  - Phi định danh & Windows: `corrections.csv` chỉ xuất 18 cột phi định danh + `REASON_CODES` (0 `reasons.text`/PHI), UTF-8 + LF (`newline=""`, `lineterminator="\n"`).
  - Tương thích: `ast.parse(..., feature_version=(3, 9))` → `PY39_AST_OK`; `scripts/check_portability.py scripts/ekb_report.py tests/test_ekb_report.py` → `OK: 0 portability violations found.` (exit 0).
- Findings (không có lỗi chặn/nên sửa):
  - `scripts/ekb_report.py:47-66` — `CSV_COLUMNS` không có `graft_volume_changed` của `plan_deltas` (đã có `graft_volume_mm3`, `graft_type_changed`) — `ghi chú`
  - `scripts/ekb_report.py:128-129` — gọi `kb.verify()` rồi `kb.records()` xác thực chuỗi hash 2 lần (đọc lại I/O nhẹ, không ảnh hưởng tính đúng) — `ghi chú`
- Lệnh pytest: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A8-01 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest tests/test_ekb_report.py -v` → `35 passed in 0.87s`
- Lệnh pytest full: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A8-01 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q` → `903 passed, 59 xfailed in 45.56s`
TIẾP: Lead review wp/A8-01 (I015 + I015C PASS)
