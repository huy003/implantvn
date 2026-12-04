> **LỖI THỜI (05/12/2026):** Chỉ dùng nếu bật dispatcher (tùy chọn, `HANDOFF.md` §4); hôm nay giao việc bằng `ANTIGRAVITY_PROMPTS.md`. Nguồn chính thức: `PROJECT_CONTEXT.md`, `TASK_BOARD.md`, `CURRENT_STATE.md`. Giữ file này để tra cứu lịch sử.

# QUEUE_SEED — lệnh nạp hàng đợi (chạy sau khi đã chép tools từ GXT)

> **CHƯA TRIỂN KHAI (Owner, 04/12):** không chạy các lệnh dưới đây cho tới khi Owner ra lệnh bắt đầu.

## Checklist trước khi triển khai
- [ ] Owner ra lệnh bắt đầu (ghi DECISIONS.md).
- [ ] Dispatcher GXT đã dừng hoặc đã thống nhất lịch xen kẽ / giảm phiên Gemini.
- [ ] `.claude/hooks/guard.py` + `.claude/settings.json` có trong repo ImplantVN.
- [ ] Chạy thử từng agent `"echo ok"` theo đúng lệnh trong `tools/agents.json`.
- [ ] Hẹn giờ Lead tự kiểm (30–60 phút).

Định tuyến theo PROTOCOL.md §3 (Owner 05/12: chỉ Lead + Gemini Neon/Carbon). Role: FIX | AUDIT | RUN | READ.
Bước kiểm của Lead không nạp vào hàng đợi.

```bash
Q="python3 outputs/agent_mailbox/tools/queue.py"
N="neon,neon2,neon3"; C="carbon,carbon2,carbon3"
# Neon — nghiên cứu
$Q add --task I008  --letter to_neon/I008.md    --role READ  --prefer $N
$Q add --task I009  --letter to_neon/I009.md    --role READ  --prefer $N
$Q add --task I016  --letter to_neon/I016.md    --role READ  --prefer $N
# Carbon — SPEC
$Q add --task I005  --letter to_carbon/I005.md  --role READ  --prefer $C
$Q add --task I007  --letter to_carbon/I007.md  --role READ  --prefer $C
$Q add --task I017  --letter to_carbon/I017.md  --role READ  --prefer $C --after I007
# Kiểm nháp Decision Engine của Lead (hai người, độc lập)
$Q add --task I014R --letter to_carbon/I014R.md --role AUDIT --prefer $C
$Q add --task I014N --letter to_neon/I014N.md   --role AUDIT --prefer $N
# Neon — module, Carbon kiểm sơ bộ
for T in I001 I002 I003 I011 I012; do
  $Q add --task $T    --letter to_neon/$T.md    --role FIX   --prefer $N
  $Q add --task ${T}C --letter to_carbon/${T}C.md --role AUDIT --prefer $C --forbid $N --after $T
done
$Q add --task I015  --letter to_neon/I015.md    --role FIX   --prefer $N --after I014R,I014N
$Q add --task I015C --letter to_carbon/I015C.md --role AUDIT --prefer $C --forbid $N --after I015
# Code lõi: Carbon viết contract/phantom → Neon kiểm chéo → (Lead kiểm) → Neon implement → Carbon kiểm
$Q add --task I004  --letter to_carbon/I004.md  --role FIX   --prefer $C --after I008
$Q add --task I004R --letter to_neon/I004R.md   --role AUDIT --prefer $N --forbid $C --after I004
$Q add --task I006  --letter to_carbon/I006.md  --role FIX   --prefer $C --after I004
$Q add --task I006R --letter to_neon/I006R.md   --role AUDIT --prefer $N --forbid $C --after I006
$Q add --task I019  --letter to_carbon/I019.md  --role FIX   --prefer $C --after I005,I014R,I014N
$Q add --task I019R --letter to_neon/I019R.md   --role AUDIT --prefer $N --forbid $C --after I019
$Q add --task I013  --letter to_neon/I013.md    --role FIX   --prefer $N --after I004R
$Q add --task I013R --letter to_carbon/I013R.md --role AUDIT --prefer $C --forbid $N --after I013
# Carbon — đo; chờ Owner duyệt tải Slicer + weights:
# $Q add --task I010 --letter to_carbon/I010.md --role RUN --prefer $C
```
Tên cờ (`--forbid`, `--role`...) theo đúng `queue.py` của GXT; nếu khác, Lead sửa file này trước khi chạy.
I013 chỉ nạp sau khi Lead đã kiểm I004 (contract) — nếu chưa, chặn I013 bằng `queue.py` trước.
