# AGENTS.md — Luật cho mọi AI agent làm việc trong repo ImplantVN

> Đọc file này TRƯỚC khi viết dòng code đầu tiên. Vi phạm mục "Luật cứng" → Technical Lead revert, không thương lượng.
> Dự án: prototype nội bộ hỗ trợ lập kế hoạch implant một răng, dùng dưới giám sát của chuyên gia. **Không dùng điều trị thật.**

## 1. Vai trò

| Vai | Ai | Quyền | Không được |
|---|---|---|---|
| **Technical Lead** | Claude | Kiến trúc, contract test, review, merge vào `main`, sở hữu `ivn/frames.py`, `ivn/geom/`, `ivn/review.py`, `ivn/report_guard.py`, `tests/contracts/` | Tự duyệt artifact lâm sàng |
| **Implementation Lead** | Gemini | Chia work package (WP) cho sub-agent, gom kết quả, mở PR | Merge vào `main`; sửa file contract/test của WP mình đang làm |
| **Sub-agent** | Gemini sub-agents | Implement đúng 1 WP trên branch `wp/<id>` | Đụng file ngoài phạm vi WP đã khai báo |
| **Product / điều phối** | Huy | Ưu tiên WP, chạy smoke test trên máy trạm, quyết định khi bất đồng | — |
| **Clinical tester** | Bác sĩ (bạn của Huy) | Chạy ca trên máy trạm, đo tay đối chiếu, duyệt mask/kế hoạch | — |
| **Clinical validator** | Chuyên gia implant | Kiểm định khi demo đạt yêu cầu, ký ngưỡng lâm sàng | — |

## 2. Luật cứng

1. **Không dữ liệu bệnh nhân trong agent, Colab, cloud, chat.** Agent chỉ làm việc với phantom synthetic và dữ liệu public. Ca thật chỉ nằm trên máy trạm phòng khám. Log, test fixture và ảnh trong PR không được chứa dữ liệu thật.
2. **Một frame chuẩn: `CBCT_LPS`, đơn vị mm.** Đổi LPS↔RAS chỉ qua `ivn.frames`. Cấm `* -1` lên tọa độ ở bất kỳ chỗ nào khác. Mọi transform phải qua `frames.assert_rigid`.
3. **Không merge nếu `pytest` có test fail.** Mọi module có hình học phải có test phantom với **đáp án giải tích**, không chỉ test "chạy không lỗi".
4. **Agent viết code không viết acceptance test cho chính nó.** Contract test do Technical Lead viết (hoặc do một agent khác model viết và Technical Lead duyệt). Sub-agent được thêm unit test riêng, nhưng không được sửa hay xóa contract test.
5. **Fail closed.** Không tính được thì raise hoặc trả `null`, **không bao giờ trả 0 hay "an toàn"**. Mask rỗng, ngoài FOV, lưới lệch, đơn vị lạ → lỗi.
6. **Không ngưỡng lâm sàng mặc định trong code.** `min_wall_mm`, `error_budget_mm`, ngưỡng clearance, trọng số xếp hạng là tham số bắt buộc, đọc từ config có người duyệt.
7. **AI/agent không bao giờ chuyển artifact sang `approved`.** Code `ivn.review` đã chặn việc này.
8. **Chữ do LLM sinh vào báo cáo phải qua `ivn.report_guard`.** Số không có trong case JSON → dùng văn mẫu.
9. **Không thêm dependency** khi chưa ghi vào `THIRD_PARTY.md` (tên, version/commit, license code, license weights/data). Được dùng code/weights license nghiên cứu cho mục đích nội bộ, nhưng phải ghi lại.
10. **Chạy được trên Windows** (máy trạm) và macOS (dev): dùng `pathlib`, không hardcode `/`, không shell-only script.

## 3. Quy trình một WP

1. Technical Lead tạo WP trong `docs/WORK_PACKAGES.md`: phạm vi file, interface, contract test (`tests/contracts/test_wp<ID>_*.py`, đánh dấu `xfail(strict=True)`), definition of done.
2. Sub-agent tạo branch `wp/<ID>`, chỉ sửa file trong phạm vi, chạy `pytest -q`.
3. Xong: gỡ marker `xfail` của contract test, toàn bộ test pass, cập nhật `docs/metrics.csv`.
4. **Cross-review** bởi model khác (Claude review code Gemini viết, và ngược lại): kiểm tra đơn vị, trục, fail-closed, test có đáp án thật không.
5. Technical Lead merge. WP đụng `geom`/`reg`/`frames` → bắt buộc thêm bước **xác nhận trên ca thật**: bác sĩ đo tay trên máy trạm và ghi kết quả.

## 4. Đầu ra WP phải có
- Code + test pass (dán output `pytest -q`).
- Một dòng trong `docs/metrics.csv`.
- Nếu đụng hình học: bảng "đáp án giải tích vs đo được".
- Ghi rõ: **synthetic** hay **đã chạy trên ca thật (máy trạm, ngày, ai xác nhận)**. Không đánh đồng hai loại.
