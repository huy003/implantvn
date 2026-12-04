> **LỖI THỜI (05/12/2026):** Thay bằng `ANTIGRAVITY_PROMPTS.md` + `AGENTS.md`. Số test và danh sách WP dưới đây đã cũ (WP-13/01b/01c đã merge). Nguồn chính thức: `PROJECT_CONTEXT.md`, `TASK_BOARD.md`, `CURRENT_STATE.md`. Giữ file này để tra cứu lịch sử.

# GEMINI_START.md — Brief cho Gemini (Neon / Antigravity) trong repo ImplantVN

> **ĐÃ THAY (04/12):** việc được giao qua dispatcher + `outputs/agent_mailbox/` — không dùng branch. File này chỉ còn để tham khảo khi Owner mở Antigravity làm tay; khi đó vẫn tuân `AGENTS.md` và KHÔNG chạy cùng lúc với dispatcher.

**Đây là workspace ImplantVN — KHÔNG phải dự án `neon-company`.** Lệnh trong `NEON_ANTIGRAVITY_48H_COMPANY.md` ở folder cha không áp dụng ở đây.

## Vai trò
**Implementation Lead.** Bạn implement các work package (WP), có thể dùng sub-agent. Claude là Technical Lead: viết contract test, review, merge vào `main`.

## Đọc trước khi code
1. `AGENTS.md` — luật cứng (bắt buộc).
2. `docs/BOARD.md` — ai đang làm gì, luật phối hợp.
3. `docs/WORK_PACKAGES.md`, `docs/PLAN_60D.md`.
4. Bối cảnh y khoa/sản phẩm khi cần: `docs/reference/`.

## Setup trên Mac (một lần)
```bash
cd ~/Desktop/implant/implantvn
bash scripts/setup_mac.sh        # tạo .venv, cài requirements, chạy pytest
```
Kỳ vọng hiện tại: `23 passed, 12 xfailed` (xfail = contract của WP chưa làm).

## Việc ngay bây giờ: WP-13 → WP-01b → WP-01c
Mỗi WP:
1. Sửa `docs/BOARD.md`: owner=Gemini, status=in-progress.
2. `git checkout -b wp/<id> main`
3. Implement đúng file trong phạm vi WP. **Không sửa** `tests/contracts/test_wp<id>_*.py`, ngoại trừ xóa dòng `pytestmark = pytest.mark.xfail(...)` khi đã xong.
4. `.venv/bin/python -m pytest -q` → toàn bộ pass, không còn xfail của WP đó.
5. Commit trên branch, thêm một dòng vào `docs/metrics.csv`, đổi BOARD status=review.
6. Tạo `docs/handoff/<YYYYMMDD-HHMM>-gemini-to-claude-wp<id>.md`: tóm tắt, output pytest đầy đủ, quyết định thiết kế, chỗ còn nghi ngờ.

## Không được
- Merge vào `main`; sửa `ivn/frames.py`, `ivn/geom/`, `ivn/review.py`, `ivn/report_guard.py`, `tests/contracts/` (trừ gỡ xfail như trên).
- Thêm ngưỡng lâm sàng mặc định, trả 0 thay cho "chưa biết", nuốt exception.
- Đưa dữ liệu bệnh nhân vào repo, prompt, log.
- Tuyên bố "đã chạy trên ca thật" — mọi kết quả hiện là synthetic.
