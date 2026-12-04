# I003 DONE — WP-01c (`ivn/case_store.py`)
- Branch: `wp/01c` (tách từ `main`, chưa merge). Mức kiểm chứng: **synthetic/unit** (phantom DICOM, chưa chạy ca thật).
- Đã sửa: `ivn/case_store.py`, `tests/test_case_store_extra.py`, gỡ 1 dòng `xfail` ở `tests/contracts/test_wp01c_case_store.py`, `docs/metrics.csv`, `docs/BOARD.md`, `docs/handoff/20261204-1630-gemini-to-claude-wp01c.md`.
- Dùng `pathlib` (tương thích Windows/macOS), `audit.log` JSONL append-only, atomic write `raw/manifest.json`, hỗ trợ cả file đơn lẫn thư mục CBCT (SHA-256 từng file + tổng hợp, bắt thêm/xóa/sửa và path traversal).
- `scan_dicom_identifiers` quét đệ quy cả Sequence, bắt `PatientName`/`PatientID` lệch `case_id`, thẻ PS3.15, `BurnedInAnnotation=YES`, private tags — không rò rỉ giá trị PHI thô. `assert_purpose` fail-closed (`revoked`, list check).
- Lệnh kiểm lại:
```bash
git checkout wp/01c && .venv/bin/python -m pytest -q
```
- Kết quả: `34 passed, 7 xfailed` (0 xfail còn lại cho WP-01c; 11/11 test WP-01c pass).
- Chi tiết & điểm cần review: `docs/handoff/20261204-1630-gemini-to-claude-wp01c.md`.
TIẾP: Astra (dự phòng: cc) thực hiện I003R kiểm tra `wp/01c`.
