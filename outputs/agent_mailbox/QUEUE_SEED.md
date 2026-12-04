# QUEUE_SEED — lệnh nạp hàng đợi (chạy sau khi đã chép tools từ GXT)

> **CHƯA TRIỂN KHAI (Owner, 04/12):** không chạy các lệnh dưới đây cho tới khi Owner ra lệnh bắt đầu.

## Checklist trước khi triển khai
- [ ] Owner ra lệnh bắt đầu (ghi DECISIONS.md).
- [ ] Dispatcher GXT đã dừng hoặc đã thống nhất lịch xen kẽ / giảm phiên Gemini.
- [ ] `.claude/hooks/guard.py` + `.claude/settings.json` có trong repo ImplantVN.
- [ ] Chạy thử từng agent `"echo ok"` theo đúng lệnh trong `tools/agents.json`.
- [ ] Hẹn giờ Lead tự kiểm (30–60 phút).

Định tuyến 04/12: dồn tối đa cho Neon/Carbon; cc chỉ ra đề (I004, I006) và kiểm code lõi.

```bash
Q="python3 outputs/agent_mailbox/tools/queue.py"
# Neon — khối lượng + nghiên cứu (chạy song song)
$Q add --task I001  --letter to_neon/I001.md    --role BUILD    --prefer neon,hydrogen,cc
$Q add --task I002  --letter to_neon/I002.md    --role BUILD    --prefer neon,hydrogen,cc
$Q add --task I003  --letter to_neon/I003.md    --role BUILD    --prefer neon,hydrogen,cc
$Q add --task I008  --letter to_neon/I008.md    --role RESEARCH --prefer neon,carbon,sol
$Q add --task I009  --letter to_neon/I009.md    --role RESEARCH --prefer neon,carbon,sol
$Q add --task I011  --letter to_neon/I011.md    --role BUILD    --prefer neon,hydrogen,cc
$Q add --task I012  --letter to_neon/I012.md    --role BUILD    --prefer neon,hydrogen,cc
# Carbon — kiểm 100% việc Neon
$Q add --task I001R --letter to_carbon/I001R.md --role REVIEW --prefer carbon,astra --after I001
$Q add --task I002R --letter to_carbon/I002R.md --role REVIEW --prefer carbon,astra --after I002
$Q add --task I003R --letter to_carbon/I003R.md --role REVIEW --prefer carbon,astra --after I003
$Q add --task I011R --letter to_carbon/I011R.md --role REVIEW --prefer carbon,astra --after I011
$Q add --task I012R --letter to_carbon/I012R.md --role REVIEW --prefer carbon,astra --after I012
# Khác hãng — đụng tiền / lấy mẫu
$Q add --task I001X --letter to_astra/I001X.md  --role REVIEW --prefer astra,cc --forbid neon,carbon,hydrogen --after I001
$Q add --task I003X --letter to_astra/I003X.md  --role REVIEW --prefer astra,cc --forbid neon,carbon,hydrogen --after I003
# Carbon — SPEC
$Q add --task I005  --letter to_carbon/I005.md  --role SPEC --prefer carbon,neon,sol
$Q add --task I007  --letter to_carbon/I007.md  --role SPEC --prefer carbon,neon,sol
# cc ra đề (contract + phantom), Carbon kiểm đề
$Q add --task I004  --letter to_cc/I004.md      --role FIX --prefer cc --after I008
$Q add --task I004R --letter to_carbon/I004R.md --role REVIEW --prefer carbon,astra --forbid cc --after I004
$Q add --task I006  --letter to_cc/I006.md      --role FIX --prefer cc --after I004
$Q add --task I006R --letter to_carbon/I006R.md --role REVIEW --prefer carbon,astra --forbid cc --after I006
# Carbon implement code lõi theo đề của cc; cc + Astra kiểm
$Q add --task I013  --letter to_carbon/I013.md  --role BUILD  --prefer carbon,cc --after I004R
$Q add --task I013R --letter to_cc/I013R.md     --role REVIEW --prefer cc --forbid carbon,neon,hydrogen --after I013
$Q add --task I013X --letter to_astra/I013X.md  --role REVIEW --prefer astra --forbid carbon,neon,hydrogen --after I013
# Chờ Owner duyệt tải Slicer + weights trước khi nạp:
# $Q add --task I010 --letter to_carbon/I010.md --role MEASURE --prefer carbon,neon
```
Tên cờ (`--forbid`, `--role`...) theo đúng `queue.py` của GXT; nếu khác, Lead sửa file này trước khi chạy.
