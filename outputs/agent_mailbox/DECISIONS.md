# DECISIONS — sổ quyết định đã chốt (ngày · ai · quyết định)

- 2026-12-01 · Owner · Demo V1 duy nhất, đủ F01–F14; không chia V0.1–V0.4. Bán tự động + bác sĩ hiệu chỉnh được chấp nhận.
- 2026-12-01 · Lead · UI = một extension 3D Slicer desktop; không làm web trong V1. Logic ở package Python thuần `ivn/`.
- 2026-12-01 · Lead · Frame chuẩn `CBCT_LPS` mm; đổi LPS↔RAS chỉ qua `ivn.frames`.
- 2026-12-01 · Lead · Thể tích ghép tính bằng occupancy supersampled (đếm voxel theo tâm lệch +22% trên phantom 72 mm³).
- 2026-12-04 · Owner · Mục tiêu hiện tại: kiểm thử + dùng nội bộ dưới giám sát chuyên gia; chưa ưu tiên thương mại/gọi vốn. Mục tiêu 100% code bởi AI agent; 60 ngày là giả thuyết, đo tốc độ rồi dự báo lại.
- 2026-12-04 · Lead · Sửa 3 lỗi `ivn_geom` do review ngoài nêu: collision bỏ sót cấu trúc nằm trong thân implant (false-safe), kiểm tra affine tường minh, occupancy giới hạn theo bbox.
- 2026-12-04 · Owner · Áp dụng quy trình đội agent GXT (mailbox + dispatcher) cho ImplantVN.
- 2026-12-04 · Lead · Code lõi (frames/geom/reg/planner, contract) do cc làm, Carbon + Astra kiểm; module khối lượng do Neon làm, khác hãng kiểm.
- 2026-12-04 · Owner · Tận dụng tối đa quota Gemini Neon/Carbon cho ImplantVN.
- 2026-12-04 · Lead · Đảo vai: Gemini (Carbon) implement cả code lõi theo contract do cc viết; cc chỉ ra đề + kiểm code lõi cùng Astra. Neon: module khối lượng, UI, nghiên cứu. Carbon: SPEC, đo, review 100% việc của Neon. Kiểm khác hãng bắt buộc ở code lõi và chỗ đụng tiền/đơn vị; lấy mẫu ~1/3 ở phần còn lại.
- 2026-12-04 · Owner · Trước mắt CHỈ xây hệ thống làm việc, CHƯA triển khai: không nạp QUEUE, không chạy dispatcher, không agent nào nhận việc cho tới khi Owner ra lệnh.
- 2026-12-04 · Lead · Chép 5 tool từ GXT (bản 04/12 đã có: tự dừng agent khi lead huỷ việc, mở lại việc dở khi khởi động, lỗi tài khoản/hết credit = hết quota, ghi trạng thái atomic). `agents.json` giữ nguyên lệnh; chỉ đổi khóa gemini*→carbon*. `queue.py` sửa danh sách agent trong `status`. `dispatch.py` chỉ thay PROMPT dự án.
- 2026-12-04 · Lead · Bỏ mô hình branch-per-WP: dispatcher chạy mọi agent trong cùng một thư mục → agent không chạy lệnh git ghi; phạm vi file không chồng nhau; requirements/THIRD_PARTY/metrics chỉ Lead sửa; Lead commit sau khi kiểm PASS.
- 2026-12-04 · Lead · Code lõi do Carbon viết vẫn bắt buộc cc + Astra kiểm (ở GXT Carbon review vẫn lọt một ngưỡng không nguồn, Astra mới bắt được). Không bỏ bước này.
- 2026-12-04 · Lead · Trước khi triển khai phải có `.claude/hooks/guard.py` (chặn commit/push/xoá cho Claude headless) — `run_team.sh` từ chối chạy nếu thiếu.
- 2026-12-04 16:56 · Owner · Chốt quy trình đội agent chuẩn (mẫu GXT) cho ImplantVN — xem PROTOCOL.md. Định tuyến: Neon nghiên cứu; Carbon review/chạy/đo; Sol SPEC + kiểm khác hãng; cc code lõi; Fable+Astra việc khó + review lõi; Sonnet việc nhẹ. **Thay thế quyết định 04/12 16:00 (Gemini viết cả code lõi).** Giai đoạn này chỉ triển khai quy trình, không đụng code, không chạy.
- 2026-12-04 17:11 · Owner · Tận dụng triệt để Gemini, tiết kiệm quota Claude. Lead sửa lỗi diễn giải 17:00 (đã dồn cả module không lõi cho cc — bản chuẩn chỉ giao cc code lõi): module không lõi (I001–I003, I011, I012) → Neon, Sol kiểm khác hãng (I001 thêm Astra vì đụng tiền); cc chỉ còn I004, I006, I013 và là dự phòng cuối.
- 2026-12-04 18:04 · Owner · Thêm Carbon kiểm sơ bộ (I00xC) cho 5 module của Neon trước Sol; Sol vẫn là kiểm khác hãng bắt buộc.
