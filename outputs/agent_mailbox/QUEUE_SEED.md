# QUEUE_SEED — lệnh nạp hàng đợi (chạy sau khi đã chép tools từ GXT)

> **CHƯA TRIỂN KHAI (Owner, 04/12):** không chạy các lệnh dưới đây cho tới khi Owner ra lệnh bắt đầu.

## Checklist trước khi triển khai
- [ ] Owner ra lệnh bắt đầu (ghi DECISIONS.md).
- [ ] Dispatcher GXT đã dừng hoặc đã thống nhất lịch xen kẽ / giảm phiên Gemini.
- [ ] `.claude/hooks/guard.py` + `.claude/settings.json` có trong repo ImplantVN.
- [ ] Chạy thử từng agent `"echo ok"` theo đúng lệnh trong `tools/agents.json`.
- [ ] Hẹn giờ Lead tự kiểm (30–60 phút).

Định tuyến theo PROTOCOL.md (Owner chốt 04/12 16:56). Role dùng đúng bộ của queue.py GXT: FIX | AUDIT | RUN | READ.

```bash
Q="python3 outputs/agent_mailbox/tools/queue.py"
# Neon — nghiên cứu
$Q add --task I008  --letter to_neon/I008.md    --role READ  --prefer neon,neon2,sol
$Q add --task I009  --letter to_neon/I009.md    --role READ  --prefer neon,neon2,sol
# Sol — SPEC (Carbon kiểm)
$Q add --task I005  --letter to_sol/I005.md     --role READ  --prefer sol,astra
$Q add --task I007  --letter to_sol/I007.md     --role READ  --prefer sol,astra
# cc — code (module) ; Carbon kiểm khác hãng ; Astra lấy mẫu
$Q add --task I001  --letter to_cc/I001.md      --role FIX   --prefer cc,sonnet
$Q add --task I002  --letter to_cc/I002.md      --role FIX   --prefer cc,sonnet
$Q add --task I003  --letter to_cc/I003.md      --role FIX   --prefer cc,sonnet
$Q add --task I011  --letter to_cc/I011.md      --role FIX   --prefer cc,sonnet
$Q add --task I012  --letter to_cc/I012.md      --role FIX   --prefer cc,sonnet
$Q add --task I001R --letter to_carbon/I001R.md --role AUDIT --prefer carbon,carbon2,sol --forbid cc,sonnet,fable --after I001
$Q add --task I002R --letter to_carbon/I002R.md --role AUDIT --prefer carbon,carbon2,sol --forbid cc,sonnet,fable --after I002
$Q add --task I003R --letter to_carbon/I003R.md --role AUDIT --prefer carbon,carbon2,sol --forbid cc,sonnet,fable --after I003
$Q add --task I011R --letter to_carbon/I011R.md --role AUDIT --prefer carbon,carbon2,sol --forbid cc,sonnet,fable --after I011
$Q add --task I012R --letter to_carbon/I012R.md --role AUDIT --prefer carbon,carbon2,sol --forbid cc,sonnet,fable --after I012
$Q add --task I001X --letter to_astra/I001X.md  --role AUDIT --prefer astra,sol --forbid cc,sonnet,fable --after I001
$Q add --task I003X --letter to_astra/I003X.md  --role AUDIT --prefer astra,sol --forbid cc,sonnet,fable --after I003
# cc — code lõi: contract/phantom rồi registration; 2 người kiểm khác hãng
$Q add --task I004  --letter to_cc/I004.md      --role FIX   --prefer cc --after I008
$Q add --task I004R --letter to_carbon/I004R.md --role AUDIT --prefer carbon,carbon2 --forbid cc,sonnet,fable --after I004
$Q add --task I004X --letter to_astra/I004X.md  --role AUDIT --prefer astra --forbid cc,sonnet,fable --after I004
$Q add --task I006  --letter to_cc/I006.md      --role FIX   --prefer cc --after I004
$Q add --task I006R --letter to_carbon/I006R.md --role AUDIT --prefer carbon,carbon2,sol --forbid cc,sonnet,fable --after I006
$Q add --task I013  --letter to_cc/I013.md      --role FIX   --prefer cc --after I004R,I004X
$Q add --task I013R --letter to_carbon/I013R.md --role AUDIT --prefer carbon,carbon2 --forbid cc,sonnet,fable --after I013
$Q add --task I013X --letter to_astra/I013X.md  --role AUDIT --prefer astra --forbid cc,sonnet,fable --after I013
# Carbon — đo; chờ Owner duyệt tải Slicer + weights:
# $Q add --task I010 --letter to_carbon/I010.md --role RUN --prefer carbon,carbon2
```
Tên cờ (`--forbid`, `--role`...) theo đúng `queue.py` của GXT; nếu khác, Lead sửa file này trước khi chạy.
