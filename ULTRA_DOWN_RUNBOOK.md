# ULTRA_DOWN_RUNBOOK.md — chạy tiếp khi mất Gemini Ultra (Lead viết 06/12/2026)

## 0. Dấu hiệu & việc làm ngay (Huy, 5 phút)
Antigravity tự out, agent lỗi hàng loạt, tài khoản rớt khỏi Ultra → **dừng, không đăng nhập lại nhiều lần.**
1. Mỗi worktree đang làm: `cd ~/Desktop/implant/implantvn-wt/<ID> && git add -A && git commit -m "WIP: <ID> dừng do mất Ultra"` (không sao nếu test đỏ).
2. `cd ~/Desktop/implant/implantvn && git branch -v | grep wp/` → chép kết quả gửi Claude.
3. `git push` (đẩy `main`). Nhánh `wp/*` để ở máy, Claude đọc trực tiếp.
4. Nhắn Claude: "Ultra bay, chuyển dự phòng".

## 1. Trạng thái (cập nhật 06/12 22:45)
- `main` = `dfcbf0d` (sóng 1–8 + A4-03F, A3-07F, A3-08F), 1739 passed, 4 xfail (chỉ còn lỗi adapter/planner của A5-06F); snapshot `~/Desktop/implant/snapshots/`.
- Nhánh dở duy nhất: `wp/A5-06F` (code đã xong 4 lỗi; chỉ còn sửa 1 dòng contract theo `to_hydrogen/A5-06F_ANSWER.md` + kiểm chéo). Nếu mất Ultra: Claude Code sửa dòng đó, chạy pytest, Lead merge → 0 xfail → version `0.1.0`.
- Còn chặn: A2-02b DentalSegmentator thật, A10-04 workstation_check, A9-09 nạp Slicer — việc của Huy, có `docs/RUNBOOK_WINDOWS.md`, `docs/RUNBOOK_SLICER.md`.

## 2. Ai làm gì ở chế độ dự phòng
| Việc | Trước | Dự phòng |
|---|---|---|
| Kiến trúc, review, merge | Claude (Lead) | Claude (Lead) — không đổi |
| Implement code lõi | Neon | Claude Code chạy trên Mac qua **Remote Control** (Huy duyệt), từng WP nhỏ, Lead review lại diff như với Gemini; ghi DECISIONS mỗi lần Lead/Claude Code tự viết code |
| Viết test, script, tài liệu | Hydrogen | Claude Code; hoặc model miễn phí (Gemini bản thường, v.v.) qua cùng prompt trong `ANTIGRAVITY_PROMPTS.md` — kết quả vẫn phải qua pytest + Lead review |
| Kiểm chéo độc lập | Carbon/Neon | một phiên Claude khác (không phải phiên đã viết code) đọc diff + chạy probe; hoặc model miễn phí chỉ để dò lỗi, không làm căn cứ merge |
| Chạy thật Windows/Slicer/GPU | Huy | Huy (không đổi) |

Luật không đổi: worktree `../implantvn-wt/<ID>` + nhánh `wp/<ID>`, thư `to_claude/<ID>_DONE.md`, chỉ Lead merge `main`, pytest xanh + Py3.9.

## 3. Thứ tự việc khi đã mất Ultra
1. Lead đọc các nhánh `wp/*` dở: nhánh test-only có test xanh → merge; còn lại để nguyên, ghi vào TASK_BOARD.
2. Ưu tiên việc thực địa (không cần Gemini): A10-04 → A9-09 → E2E trên Windows → Colab DentalSegmentator (A2-02b).
3. Việc code tiếp theo chỉ mở khi có dữ liệu thật (lỗi từ máy trạm/ca thật). Mỗi việc ≤1 ngày công Claude Code, có contract test trước.

## 4. Lệnh nhanh
- Kiểm toàn bộ trên Mac: `cd ~/Desktop/implant/implantvn && python -m pytest -q tests slicer/ImplantVN/tests` và `python scripts/test_py39.py`.
- Snapshot thủ công: `git archive --format=zip -o ../snapshots/implantvn_main_$(git rev-parse --short HEAD).zip HEAD`.
