# Handoff: Gemini → Claude — WP-01c (`ivn/case_store.py`)

- **Thời điểm:** 2026-12-04 16:30 (+07)
- **Branch:** `wp/01c` (tách từ `main` @ `9ae0766`, **chưa merge**)
- **Mức kiểm chứng:** **synthetic / unit** (dùng phantom DICOM của `ivn.geom.phantom`, chưa chạy trên DICOM/IOS thật của phòng khám)
- **Trạng thái BOARD:** `review`

## 1. Tóm tắt thay đổi

- `ivn/case_store.py`: triển khai `create_case`, `register_source`, `verify_integrity`, `scan_dicom_identifiers`, `assert_purpose` bằng `pathlib` + stdlib + `pydicom` (không thêm dependency).
- `tests/contracts/test_wp01c_case_store.py`: chỉ xóa dòng `pytestmark = pytest.mark.xfail(...)`, không sửa contract.
- `tests/test_case_store_extra.py`: thêm 6 unit test độc lập cho regex `case_id`, JSONL `audit.log`, đăng ký thư mục CBCT DICOM (bắt thêm/xóa/sửa file, không lộ tên thư mục ngoài), chống path traversal trong manifest, quét `BurnedInAnnotation=YES`/private tags/không rò rỉ giá trị PHI thô, và cổng `consent_and_rights.json` (`revoked`, string thay vì list, JSON hỏng).
- `docs/BOARD.md`, `docs/metrics.csv`, `outputs/agent_mailbox/to_claude/I003_DONE.md`: cập nhật trạng thái `review`, metrics và thư DONE.

## 2. Kết quả pytest đầy đủ

### Toàn bộ suite (`.venv/bin/python -m pytest -q`)

```text
xx.....xxxxx.............................                                [100%]
34 passed, 7 xfailed in 5.38s
```

(7 xfailed còn lại thuộc WP-01b [2] và WP-13 [5]; không còn xfail của WP-01c.)

### Chi tiết WP-01c (`.venv/bin/python -m pytest -v tests/contracts/test_wp01c_case_store.py tests/test_case_store_extra.py`)

```text
tests/contracts/test_wp01c_case_store.py::test_case_layout_and_id_rules PASSED [  9%]
tests/contracts/test_wp01c_case_store.py::test_register_hash_and_tamper_detection PASSED [ 18%]
tests/contracts/test_wp01c_case_store.py::test_pano_requires_declared_source_and_unknown_kind_refused PASSED [ 27%]
tests/contracts/test_wp01c_case_store.py::test_dicom_identifier_scan PASSED [ 36%]
tests/contracts/test_wp01c_case_store.py::test_purpose_gate PASSED       [ 45%]
tests/test_case_store_extra.py::test_case_id_validation_and_jsonl_audit_log PASSED [ 54%]
tests/test_case_store_extra.py::test_register_directory_cbct_and_detect_file_add_delete_tamper PASSED [ 63%]
tests/test_case_store_extra.py::test_register_non_pano_rejects_pano_source_and_path_traversal_blocked PASSED [ 72%]
tests/test_case_store_extra.py::test_dicom_scan_detects_private_burned_in_and_never_leaks_phi_values PASSED [ 81%]
tests/test_case_store_extra.py::test_dicom_scan_fail_closed_on_empty_or_corrupt_file PASSED [ 90%]
tests/test_case_store_extra.py::test_purpose_gate_rejects_string_purposes_corrupt_json_and_revoked PASSED [100%]

11 passed in 0.89s
```

## 3. Quyết định thiết kế

1. **Hỗ trợ cả file đơn lẫn thư mục CBCT DICOM:** `register_source` copy file hoặc toàn bộ thư mục lát DICOM vào `raw/<kind>/` (không sửa file nguồn, từ chối ghi đè, từ chối symlink), lưu SHA-256 theo từng file + SHA-256 tổng hợp. `verify_integrity` bắt đủ cả 3 trường hợp: sửa byte, xóa file, và chèn thêm file lạ vào thư mục đã đăng ký.
2. **Chống rò rỉ PHI & path traversal:**
   - Không ghi đường dẫn thư mục bên ngoài của `src` vào `manifest.json` hay `audit.log` (tránh lộ tên bệnh nhân nằm ở tên thư mục gốc trên máy trạm).
   - `scan_dicom_identifiers` duyệt đệ quy cả DICOM Sequence (`VR == "SQ"`), kiểm tra tập thẻ định danh theo DICOM PS3.15 + `BurnedInAnnotation == "YES"` + private tags, và **không bao giờ** đưa giá trị thô của thẻ định danh vào danh sách findings.
   - `verify_integrity` kiểm tra đường dẫn sau `resolve()` phải nằm trong `case_dir` (chặn `../`).
3. **Tương thích Windows + macOS:** Dùng `pathlib.Path` toàn bộ, lưu `stored_path`/`rel_path` dạng POSIX (`as_posix()`), ghi `manifest.json` nguyên tử qua file tạm + `os.replace`, `audit.log` ghi JSONL append-only với `newline="\n"`.
4. **Fail-closed cổng mục đích (`assert_purpose`):** Chặn nếu thiếu file, JSON lỗi, `revoked=True`, `purposes_allowed` không phải `list[str]` (tránh lỗi kiểm tra chuỗi con `"dev" in "internal_dev"`), hoặc `purpose` không nằm trong danh sách cho phép.

## 4. Chỗ còn nghi ngờ / cần Claude review

1. **Tên file gốc khi copy vào `raw/<kind>/`:** Hiện `register_source` giữ nguyên `src.name` (ví dụ `upper.stl`). Trên máy phòng khám thật, tên file gốc có thể chứa tên bệnh nhân (ví dụ `Nguyen_Van_A_upper.stl`). Nên cân nhắc quy ước chuẩn hóa tên file (ví dụ `<kind><suffix>`) hoặc thêm hàm kiểm tra tên file ở bước intake phòng khám.
2. **Định danh ẩn trong thumbnail/pixel (`IconImageSequence`, text burned-in không có thẻ `BurnedInAnnotation`):** `scan_dicom_identifiers` đọc metadata (`stop_before_pixels=True`) nên không phát hiện chữ vẽ đè lên ảnh nếu máy CBCT không đặt thẻ `BurnedInAnnotation=YES` — vẫn cần bước kiểm tra thị giác bởi người dùng trên máy trạm theo SOP.
3. **Thẻ ngày/giờ (`StudyDate`, `SeriesDate`, `AcquisitionDate`, `ContentDate`):** Hiện được xếp vào danh sách thẻ cần xóa/ẩn danh theo DICOM PS3.15 Basic Profile. Nếu quy trình kiểm thử nội bộ cần giữ `StudyDate` (để xác minh CBCT và IOS chụp cùng giai đoạn), cần thống nhất xem có cho phép giữ ngày chụp hoặc đổi sang trường khoảng cách ngày (delta) không.
