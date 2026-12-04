# PROTOCOL — quy trình đội agent ImplantVN (mẫu GXT, Owner chốt 04/12/2026 16:56)

Đọc cùng `PROJECT_BRIEF.md`, `DECISIONS.md`, `ARCHITECT_TASK.md`, `/AGENTS.md`.

## 1. Vai
- **Owner (Huy):** đặt đích + luật cứng (secrets, commit, vùng cấm sửa); duyệt tải file / tốn tiền; ủy quyền Lead quyết kỹ thuật.
- **Lead (Claude, phiên chat chính):** kiến trúc, viết thư việc, kiểm khác hãng mọi việc code, đưa vào hàng đợi, chấm ở mốc, chốt khi agent bất đồng; báo Owner NGAY khi có bước tiếp hoặc cần quyết (kèm câu hỏi), không đợi Owner hỏi. Lưu bối cảnh vào `LEAD_HANDOFF.md` để mở chat mới không phải kéo lịch sử dài.
- **Agent:** CLI chạy nền trong repo trên Mac. Không ai tự chấm việc của mình.

## 2. Hạ tầng (`outputs/agent_mailbox/`, tools chép từ GXT bản 04/12)
- `QUEUE.jsonl` + `tools/queue.py` (add / next / beat / done / ask / quota / status, khoá flock).
- `tools/dispatch.py`: mỗi 60 s bật agent rảnh nhận việc hợp vai; tự gửi nhịp; agent thoát chưa xong → ASK; lỗi quota / "not eligible" / "out of credits" → coi như vắng, agent dự phòng nhận; Lead đổi trạng thái việc → tự dừng agent.
- `tools/agents.json` (lệnh từng agent — giữ đúng bản đã chạy ở GXT), `tools/run_team.sh` (chạy một bản duy nhất, caffeinate), `tools/metrics.py`.
- `PROJECT_BRIEF.md` · `PROTOCOL.md` · `DECISIONS.md` · `STATE.md` · `ARCHITECT_TASK.md` (bảng phạm vi) · `LEAD_HANDOFF.md` · `trials.jsonl`.
- Thư việc `to_<agent>/<VIỆC>.md`. Agent ghi `to_claude/<VIỆC>_DONE.md` ≤15 dòng (có lệnh kiểm, dòng cuối `TIẾP: <ai> làm <gì>`) hoặc `<VIỆC>_ASK.md`.
- Agent dùng chung một thư mục làm việc → **không lệnh git ghi** (chỉ status/diff/log), phạm vi file các việc song song không chồng nhau, Lead commit sau khi việc kiểm PASS.

## 3. Định tuyến (Owner 05/12: bỏ Sol, Astra, cc, Fable, Sonnet — chỉ Lead + Gemini)
| Ai | Làm |
|---|---|
| **Lead (Claude, phiên chat chính)** | Kiến trúc, chia việc, interface + tiêu chí nghiệm thu, **kiểm khác hãng bắt buộc mọi việc code** (thay Sol/Astra), quản lý git, commit `main`. Chỉ tự viết code khi Gemini không giải được (ghi DECISIONS) |
| Gemini **Neon** (agy, xhigh) | Nghiên cứu repo/tài liệu/API; implement module (không lõi + lõi theo contract đã duyệt); kiểm chéo việc của Carbon |
| Gemini **Carbon** (agy, high) | Contract test + phantom (code lõi), SPEC, kiểm sơ bộ việc của Neon, chạy script, đo, benchmark |

- Người viết contract ≠ người implement: Carbon viết contract/phantom → Neon implement → Carbon kiểm sơ bộ → Lead kiểm (khác hãng). Việc của Carbon → Neon kiểm chéo → Lead kiểm.
- Việc do Lead viết (vd nháp Decision Engine) → Carbon + Neon kiểm (khác hãng với Lead); Lead không tự kiểm việc mình.
- Bước kiểm của Lead KHÔNG nạp vào hàng đợi: Lead làm khi có thư DONE của bước kiểm Gemini cuối cùng.
- `tools/agents.json` còn mục cc/sol/astra/fable/sonnet nhưng không danh sách `--prefer` nào gọi tới. Khi tài khoản Gemini bị chặn: việc chờ, Lead báo Owner (không tự chuyển sang Claude).
- Gemini CLI đã bị cắt cho tài khoản cá nhân → `script -q /dev/null agy -p … --model …`.

## 4. Luật chất lượng
1. Người làm ≠ người kiểm. Mọi việc code qua **Lead kiểm (khác hãng)**; code lõi qua thêm một agent Gemini kiểm trước (ở GXT một người kiểm sót ngưỡng không nguồn, người thứ hai mới bắt được).
2. Không bịa số: ngưỡng không nguồn chỉ là số đo (`THAM_SO_MO`), không thành điều kiện chặn; trích dẫn có `file:dòng` / URL.
3. Khoá sha256 code + luật chấm + dự đoán TRƯỚC khi chạy; nhìn rồi sửa = trial mới (ghi `trials.jsonl`, in cả số cũ và mới).
4. Dữ liệu sạch dùng một lần (ca thật dùng để báo cáo, không để chỉnh rồi báo lại trên chính nó); dừng trước bước chạy nếu code còn lỗi. Thiếu dữ liệu → `KHÔNG ĐỦ`, không nới luật. Synthetic ≠ lâm sàng.
5. Phạm vi đóng băng: chỉ ghi file trong dòng của việc ở `ARCHITECT_TASK.md`; thiếu dòng → dừng, ASK.

## 5. Họp khi đổi hướng (≈ 2 giờ, hết lượt Lead chốt dù còn bất đồng)
Thư họp (đích, số liệu hiện tại, nút thắt, 6 câu hỏi: đường ngắn nhất? phần mờ làm sao? một đề xuất đột phá + cách thử ≤1 ngày? rủi ro? mình nhận gì? dừng gì? + giả thuyết của Lead) → mỗi agent 1 trang (song song; một agent tìm tài liệu ngoài) → tổng hợp vòng 1 → luồng `TEAM/<HỌP>/thread/` (mỗi lượt `<HHMM>_<agent>.md` ≤25 dòng, trả lời `@tên` kèm trích, `HỎI @tên`) → điều phối liệt kê đồng thuận/tranh chấp → lượt 2 (chỉ trả lời tranh chấp có tên mình; không bị gọi thì 3 dòng "ĐỒNG Ý") → tổng hợp cuối → người khác phản biện → Lead chốt, giao việc ngay. Mẫu: `TEAM/MEETING_TEMPLATE.md`.

## 6. Lead vận hành
- Giao việc = thư + dòng phạm vi + `queue.py add` cùng một lượt; người kiểm là việc `--after` việc chính.
- Đổi hướng → chặn phụ thuộc việc cũ TRƯỚC (để dispatcher không tự bật việc cũ).
- Tự kiểm 30–60 phút: `queue.py status` (**KHÔNG** chạy `queue.py next`), đọc DONE/ASK, kiểm 1–2 con số trên đĩa, gỡ ASK (đổi agent dự phòng), xem log lỗi quota/tài khoản, kiểm dispatcher còn sống (`QUOTA/seen.json` có cập nhật).
- Chấm ở mốc: đọc kết quả + bản kiểm độc lập, ghi `DECISIONS.md` một dòng, giao bước sau. Đo hiệu quả bằng `tools/metrics.py`; agent hay bị bắt lỗi thì đổi vai.

## 7. Đừng
- Chạy 2 dispatcher; chạy song song với dispatcher GXT (chung tài khoản → giành quota, Gemini dễ bị chặn).
- Giao việc thiếu dòng phạm vi; kết luận khi chưa kiểm; Lead tự implement thay Gemini khi chưa ghi lý do vào DECISIONS.
