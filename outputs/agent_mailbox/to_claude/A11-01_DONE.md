# A11-01 — BSP-M3-01 · bằng chứng L4 synthetic

- `ivn/pano.py:_number_segmented_teeth` gọi K20 từ `assign_fdi_numbers` sau phân đoạn. Luồng demo và Pano presenter nhận nhãn theo thành phần răng.
- `draft_ai` + `requires_doctor_confirmation=True`. Thiếu mask hoặc gán mơ hồ trả `not_computable`; răng chưa rõ có mã `None`, vị trí implant không tự điền.
- Cấu hình K20 bắt buộc trên luồng mask phân đoạn. Demo dùng tham số benchmark K20 hiện có. Luồng thật cần cấu hình được duyệt.
- Kiểm thử tệp thay đổi và `tests/e2e`: 33 passed. Kiểm tra portability: 0 lỗi.

| Phantom synthetic | Đáp án giải tích | Đo được |
|---|---|---|
| R46 | 31 mã răng, vắng 46 | 31/31 |
| R16 | 31 mã răng, vắng 16 | 31/31 |

- Kiểm chứng trên macOS với phantom synthetic. Còn chờ Windows và ca thật.
