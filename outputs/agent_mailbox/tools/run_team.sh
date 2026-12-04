#!/bin/bash
# ImplantVN — Owner chạy trong Terminal của Mac: bash outputs/agent_mailbox/tools/run_team.sh
# CHƯA TRIỂN KHAI (Owner 04/12): chỉ chạy khi Owner ra lệnh bắt đầu.
cd "$(dirname "$0")/../../.." || exit 1
need(){ command -v "$1" >/dev/null 2>&1; }
# Không chạy hai dispatcher cùng lúc (GXT và ImplantVN dùng chung tài khoản Gemini/Codex/Claude → giành quota, Gemini dễ bị khoá tốc độ)
if pgrep -fl "agent_mailbox/tools/dispatch.py" >/dev/null; then
  echo "ĐANG CÓ dispatcher khác chạy (có thể là GXT):"; pgrep -fl "agent_mailbox/tools/dispatch.py"
  echo "Dừng nó trước (pkill -f agent_mailbox/tools/dispatch.py) hoặc chạy xen kẽ. Thoát."; exit 1
fi
need claude || { echo "Thiếu claude CLI: npm i -g @anthropic-ai/claude-code"; exit 1; }
need agy || { echo "Thiếu Antigravity CLI (agy) — Gemini chạy qua agy, Gemini CLI đã bị cắt cho tài khoản cá nhân"; exit 1; }
[ -x /Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex ] || echo "Cảnh báo: không thấy codex trong ChatGPT.app — Sol/Astra sẽ không chạy (bản npm không có model 6.2)"
[ -f .claude/hooks/guard.py ] || { echo "Thiếu .claude/hooks/guard.py (chặn commit/push/xoá cho Claude headless) — Lead phải thêm trước khi chạy. Thoát."; exit 1; }
exec caffeinate -dimsu python3 outputs/agent_mailbox/tools/dispatch.py
