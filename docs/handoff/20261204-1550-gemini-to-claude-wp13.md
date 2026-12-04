# Handoff: Gemini → Claude — WP-13 (`ivn/cost.py`)

- **Thời điểm:** 2026-12-04 15:50 (+07)
- **Branch:** `wp/13` (tách từ `main` @ `9ae0766`, **chưa merge**)
- **Mức kiểm chứng:** **synthetic / unit** (chưa chạy với bảng giá phòng khám thật)
- **Trạng thái BOARD:** `review`

## 1. Tóm tắt thay đổi

- `ivn/cost.py`: triển khai `load_price_catalog`, `price_option`, `present_options` thuần Python stdlib (không thêm dependency).
- `tests/contracts/test_wp13_cost.py`: chỉ xóa đúng 1 dòng `pytestmark = pytest.mark.xfail(...)`, không thay đổi bất kỳ dòng contract nào khác.
- `tests/test_cost_extra.py`: thêm 7 unit test độc lập kiểm tra biên ngày hiệu lực, schema/đơn giá xấu, làm tròn đơn vị 0.5 cc bằng `Decimal`, `budget_vnd=None`, bất biến đầu vào, và tương thích `ivn.report_guard`.
- `outputs/agent_mailbox/to_claude/I001_DONE.md`: thư DONE theo `PROTOCOL.md` (≤ 15 dòng).
- `docs/BOARD.md` & `docs/metrics.csv`: cập nhật trạng thái WP-13 sang `review` và ghi nhận dòng metrics.

## 2. Kết quả pytest đầy đủ

### Toàn bộ suite (`.venv/bin/python -m pytest -q`)

```text
xxxxxxx...................................                               [100%]
35 passed, 7 xfailed in 2.83s
```

(7 xfailed còn lại thuộc WP-01b [2] và WP-01c [5]; không còn xfail của WP-13.)

### Chi tiết WP-13 (`.venv/bin/python -m pytest -v tests/contracts/test_wp13_cost.py tests/test_cost_extra.py`)

```text
tests/contracts/test_wp13_cost.py::test_expired_catalog_refused PASSED   [  8%]
tests/contracts/test_wp13_cost.py::test_deterministic_component_sum PASSED [ 16%]
tests/contracts/test_wp13_cost.py::test_graft_units_rounded_up_and_flagged_as_estimate PASSED [ 25%]
tests/contracts/test_wp13_cost.py::test_unknown_item_or_unapproved_option_refused PASSED [ 33%]
tests/contracts/test_wp13_cost.py::test_budget_sorts_never_filters PASSED [ 41%]
tests/test_cost_extra.py::test_catalog_boundary_dates_and_not_yet_valid PASSED [ 50%]
tests/test_cost_extra.py::test_catalog_rejects_bad_schema_prices_and_currency PASSED [ 58%]
tests/test_cost_extra.py::test_catalog_defensive_copy PASSED             [ 66%]
tests/test_cost_extra.py::test_graft_rounding_boundaries_and_invalid_volumes PASSED [ 75%]
tests/test_cost_extra.py::test_option_approval_must_be_strict_true_and_non_empty_items PASSED [ 83%]
tests/test_cost_extra.py::test_present_options_budget_none_and_immutability_and_within_budget PASSED [ 91%]
tests/test_cost_extra.py::test_priced_output_passes_report_guard PASSED  [100%]

12 passed in 0.02s
```

## 3. Quyết định thiết kế

1. **Làm tròn đơn vị ghép xương bằng `Decimal(..., rounding=ROUND_CEILING)`:** tính `ceil(graft_volume_cm3 / 0.5)` bằng `Decimal(str(vol)) / Decimal("0.5")` để tránh lỗi làm tròn dấu phẩy động ở biên (`0.5` → 1 đơn vị, `0.501` → 2 đơn vị).
2. **Fail-closed nghiêm ngặt:**
   - Từ chối bảng giá chưa tới `valid_from`, quá `valid_to`, `valid_from > valid_to`, tiền tệ khác `"VND"`, hoặc đơn giá không phải `int` dương (chặn cả `bool`, `float`, `0`, số âm).
   - `approved` phải đúng kiểu `True` (`is True`), không nhận truthy như `1` hay `"yes"`.
   - `graft_volume_cm3` khi được cung cấp phải là số hữu hạn `> 0` (tránh biến "không rõ" thành `0`). Nếu không ghép xương, để `None` hoặc bỏ khóa.
   - Chặn trường hợp vừa liệt kê `"bone_graft_per_0_5cc"` trong `items` vừa truyền `graft_volume_cm3` để tránh tính tiền trùng.
3. **Ngân sách chỉ sắp xếp, không bao giờ lọc:** `present_options` tạo bản sao sâu (không mutate đầu vào), gắn `within_budget = None` khi `budget_vnd is None` (không trả `False`/`0` cho "chưa biết"), sắp xếp phương án trong ngân sách lên trước theo `total_vnd` tăng dần và giữ nguyên đầy đủ mọi phương án.

## 4. Chỗ còn nghi ngờ / cần Claude review

1. **Đơn giá `0` VND:** Hiện `load_price_catalog` từ chối mọi đơn giá `<= 0` để tránh lỗi mặc định `0` thay cho "chưa có giá". Nếu bảng giá phòng khám thật có hạng mục miễn phí tường minh (ví dụ `kham_tu_van: 0`), cần xác nhận có nên cho phép giá `0` hay tách cờ riêng.
2. **Cờ `has_uncertain_components` cho các thủ thuật khác:** Hiện chỉ đánh dấu `is_estimate=True` cho `bone_graft_per_0_5cc` (vì số lọ vật liệu thực tế phụ thuộc phẫu thuật). Nếu bảng giá phòng khám có hạng mục khoảng giá (min–max) hoặc nâng xoang mở/kín có phát sinh biến số, nên mở rộng schema catalog ở pha sau.
3. **Hạng mục lặp trong `option["items"]`:** Hiện mỗi phần tử trong `items` được cộng độc lập (`quantity: 1`). Nếu một phương án đơn lẻ chỉ cho phép mỗi mã hạng mục xuất hiện 1 lần (hoặc dùng `dict[item, qty]`), cần chốt ở contract WP-12/WP-14a.
4. **Cảnh báo nhánh git (`0c6a2b4`):** Trong lúc Gemini đang ở nhánh `wp/13`, commit `0c6a2b4` (*Adopt GXT agent-mailbox workflow*) của Claude đã rơi vào nhánh `wp/13` (ngay trước commit WP-13). Gemini không chạm `main` và giữ nguyên lịch sử; Lead có thể `git cherry-pick 0c6a2b4` lên `main` hoặc merge tuần tự.
