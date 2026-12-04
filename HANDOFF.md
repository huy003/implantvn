# HANDOFF.md — quy trình Claude ↔ Gemini ↔ Windows

## 1. Cơ chế thực tế (đã kiểm 05/12/2026)

| Câu hỏi | Trả lời | Bằng chứng |
|---|---|---|
| Claude gọi trực tiếp Gemini/Antigravity? | **Không, từ phiên chat này.** Shell của Lead là VM Linux, không có `agy`, không có mạng ra ngoài. | `which agy` rỗng; `pip install` báo không có mạng |
| Claude giao việc cho sub-agent Antigravity? | **Gián tiếp:** Lead viết task vào repo + prompt; Huy dán prompt vào Antigravity. | — |
| Claude theo dõi trạng thái từng agent? | **Qua repo:** nhánh `wp/<ID>`, commit, thư `to_claude/<ID>_DONE.md`/`_ASK.md`. Không thấy màn hình Antigravity. | `git branch -a -vv` |
| Kênh trao đổi khả dụng | Repo chung trên Mac (`~/Desktop/implant/implantvn`). Có thể thêm: phiên **Remote Control** (Claude Code chạy trên Mac host) gọi `agy -p` như dispatcher đã viết — **chưa xác minh**, cần Huy duyệt. | `outputs/agent_mailbox/tools/agents.json` |
| Nhiều Git worktree cho Gemini làm song song? | **Có.** Repo git chuẩn; Antigravity (chạy trên Mac host) tạo được worktree. Lead đã thấy nhánh `wp/13`, `wp/01b`, `wp/01c` Gemini tạo trước đây. | `git worktree list` |
| Claude review commit của Gemini trên Mac? | **Có**, đọc nhánh/diff trực tiếp; chạy pytest trong container của Lead (VM thiếu numpy). Không có PR vì repo chưa có remote GitHub. | merge `3a91335` |
| Windows chạy code và gửi log về? | Qua `collect_logs.py` → zip → Huy chép vào `inbox/windows_logs/` (A10-01 tạo script). | `ENVIRONMENT.md` §5 |
| Mất Gemini Ultra thì Claude tiếp quản? | **Có, nếu mọi thứ nằm trong repo** (đúng mục tiêu bộ file này). Claude không chạy được GPU/Slicer; phần chạy thật vẫn cần máy trạm. Claude headless (cc) có thể bật lại cho implement nếu Owner đồng ý. | — |

## 2. Vòng đời một work package

```
Lead: thêm WP vào TASK_BOARD.md (ready) + prompt trong ANTIGRAVITY_PROMPTS.md (+ thư I0xx nếu có)
Huy: mở Antigravity tại ~/Desktop/implant/implantvn, dán "Prompt tổng" một lần, rồi dán prompt nhóm
Gemini: git worktree add ../implantvn-wt/<ID> -b wp/<ID> main
        đọc file bắt buộc → làm → python -m pytest -q → commit trên wp/<ID>
        ghi outputs/agent_mailbox/to_claude/<ID>_DONE.md (trong nhánh) → báo Huy "xong <ID>"
(Carbon kiểm sơ bộ nếu là module của Neon/Hydrogen — ghi <ID>C_DONE.md)
Huy: nhắn Lead "review <ID>" (hoặc danh sách)
Lead: đọc diff main...wp/<ID>, chạy pytest, probe độc lập (code lõi) → merge hoặc CHANGES-REQUESTED
      (ghi to_<agent>/<ID>_FIX.md trong main, Huy dán lại cho Gemini)
Lead: cập nhật TASK_BOARD.md, CURRENT_STATE.md, DECISIONS.md (nếu có quyết định), metrics.csv
```
Gemini **không merge vào `main`**, không rebase nhánh của agent khác, không xóa nhánh. Sau khi Lead merge, Gemini xóa worktree của mình (`git worktree remove`).

## 3. Code lõi qua hai lớp
Carbon viết contract/phantom → Neon kiểm chéo → Lead duyệt contract → Neon implement → Carbon kiểm → Lead kiểm từng dòng. Code Lead tự viết → Carbon + Neon kiểm độc lập.

## 4. Dispatcher (tùy chọn)
`outputs/agent_mailbox/tools/run_team.sh` + `dispatch.py` chạy agent headless (`agy -p`) theo `QUEUE.jsonl`. Chưa từng chạy; thiết kế cho một thư mục làm việc chung (không worktree). Hôm nay dùng Antigravity tương tác + worktree. Chỉ bật dispatcher khi Owner ra lệnh và sau khi sửa `dispatch.py` cho chạy trong worktree.

## 5. Windows
Mac → Windows: `git pull` (khi có remote) hoặc snapshot zip. Windows → Mac: zip log (không PHI). Chạy ca thật chỉ do người ở phòng khám làm; kết quả đo đối chiếu ghi vào biên bản (ai, ngày, commit), Lead mới được đổi trạng thái sang `merged-realcase`.
