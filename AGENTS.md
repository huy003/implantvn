# AGENTS.md — Luật cho mọi AI agent làm việc trong repo ImplantVN

> Đọc theo thứ tự TRƯỚC khi viết dòng code đầu tiên: `PROJECT_CONTEXT.md` → file này → `ENVIRONMENT.md` → `docs/ARCHITECTURE.md` → `TASK_BOARD.md` → `CURRENT_STATE.md` → `HANDOFF.md` → thư việc của mình. Vi phạm mục "Luật cứng" → Technical Lead revert, không thương lượng.
> Dự án: prototype nội bộ hỗ trợ lập kế hoạch implant một răng, dùng dưới giám sát của chuyên gia. **Không dùng điều trị thật.**

## 1. Vai trò

| Vai | Ai | Quyền | Không được |
|---|---|---|---|
| **Technical Lead** | Claude (`CLAUDE.md`) | Kiến trúc, chia việc, tiêu chí nghiệm thu, kiểm khác hãng, merge vào `main`, sở hữu `ivn/frames.py`, `ivn/geom/`, `ivn/review.py`, `ivn/report_guard.py`, `tests/contracts/` | Tự duyệt artifact lâm sàng |
| **Implementation** | Claude sub-agent Sonnet (Development) từ 08/12/2026; Gemini / Antigravity (Neon, Carbon, Hydrogen, Orchestrator, sub-agent) khi Owner mở — model theo `TASK_BOARD.md` | Làm đúng WP được giao trong worktree riêng, commit trên nhánh `wp/<ID>` | Merge vào `main`; push; sửa contract của việc mình đang làm |
| **Research / Review** | Claude sub-agent Haiku (khảo sát BSR), Sonnet Research (phân tích sâu), Sonnet Reviewer (audit độc lập) | Đọc trực tiếp dữ liệu gốc BSR; viết dossier ngoài repo; audit + probe | Chép pseudocode/assembly BSR vào repo (xem `docs/knowledge/README.md` mục B) |
| **Agent (dispatcher, tùy chọn)** | Neon, Carbon chạy headless qua `agy -p` (chưa từng chạy) | Làm đúng 1 việc trong hàng đợi, chỉ sửa file trong phạm vi | Chạy lệnh git ghi (dispatcher dùng thư mục chung); đụng file ngoài phạm vi |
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
11. **WP dùng BlueSkyResearch (Integrated R&D):** nghiên cứu sâu phương pháp BSR trước (tới công thức/hằng số), đối chiếu tài liệu và code ImplantVN hiện có (giữ nếu đã tốt, cải tiến khi có lợi ích đo được, triển khai mới khi thiếu), rồi triển khai độc lập; không chép pseudocode/assembly/tài sản BSR vào repo. Mục tiêu và giới hạn thực sự áp dụng: `docs/knowledge/README.md` (không tự thêm giới hạn khác). Đồng thời đọc mã nguồn thực tế của repo tương ứng trong `~/Desktop/implant/opensource/` (index `INDEX.md`); tái dùng code khi giấy phép MIT/Apache/BSD (ghi `THIRD_PARTY.md`), repo không LICENSE hoặc NC/SA chỉ tham khảo thuật toán — chi tiết `docs/knowledge/README.md`.

## 3. Quy trình một việc (worktree, Owner 05/12)

1. Lấy WP trạng thái `ready` trong `TASK_BOARD.md`. Tạo worktree riêng: `git worktree add ../implantvn-wt/<ID> -b wp/<ID> main`.
2. Chỉ sửa file trong cột "File" của WP. Commit trên nhánh `wp/<ID>` (được phép). **Không merge/rebase `main`, không push, không đụng nhánh agent khác.**
3. `python -m pytest -q` toàn bộ pass. Gỡ dòng xfail contract của chính WP nếu thư cho phép.
4. Ghi `outputs/agent_mailbox/to_claude/<ID>_DONE.md` (≤15 dòng) trong nhánh; báo Huy.
5. Module không lõi: Carbon kiểm sơ bộ. Code lõi (`geom`, `frames`, `reg`, `decision`, `knowledge`, planner, sinus): Lead kiểm từng dòng. Lead merge. Đụng `geom`/`reg`/`frames` → còn phải xác nhận trên máy trạm trước khi coi là xong ca thật.
6. Cross-platform: tuân `ENVIRONMENT.md` §2 (code viết trên Mac, chạy thật trên Windows).

## 4. Đầu ra WP phải có
- Code + test pass (dán output `pytest -q`).
- Số liệu quy trình: Lead lấy từ `outputs/agent_mailbox/tools/metrics.py` + ghi `docs/metrics.csv` (agent không sửa file này).
- Nếu đụng hình học: bảng "đáp án giải tích vs đo được".
- Ghi rõ: **synthetic** hay **đã chạy trên ca thật (máy trạm, ngày, ai xác nhận)**. Không đánh đồng hai loại.
