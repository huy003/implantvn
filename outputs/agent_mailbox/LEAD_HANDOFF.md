> **LỖI THỜI (05/12/2026):** Thay bằng `CLAUDE.md` + `CURRENT_STATE.md`. Nguồn chính thức: `PROJECT_CONTEXT.md`, `TASK_BOARD.md`, `CURRENT_STATE.md`. Giữ file này để tra cứu lịch sử.

# LEAD_HANDOFF — bối cảnh cho Lead (Claude) khi mở chat mới

Đọc file này + `PROJECT_BRIEF.md` + `PROTOCOL.md` + `DECISIONS.md` + 30 dòng cuối `STATE.md` là đủ để tiếp quản; không cần kéo lịch sử chat.

## Dự án
ImplantVN — prototype nội bộ hỗ trợ lập kế hoạch implant một răng (CBCT + IOS hai hàm + bite, pano tùy chọn), Demo V1 đủ F01–F14, dùng dưới giám sát chuyên gia, không dùng điều trị thật. Owner: Huy (sinh viên RHM, không tự code). Đội người: bạn của Huy (chuyên môn nha khoa, kiểm thử ở phòng khám), chú của bạn (chuyên gia implant 20 năm, kiểm định khi demo đạt). Máy: Mac M1 16 GB (dev), máy trạm Windows ở phòng khám (Slicer, inference, ca thật), Colab (chỉ dữ liệu public/synthetic).

## Repo
`~/Desktop/implant/implantvn` (git, nhánh `main`). Lõi đã có: `ivn/geom` (ingest DICOM fail-closed, clearance, width, deficit, thể tích ghép occupancy), `ivn/frames`, `ivn/review`, `ivn/report_guard`; 23 test pass, 12 xfail (contract chờ làm). Mọi kết quả là synthetic. Tài liệu nền: `docs/reference/` (kế hoạch tổng thể, lịch sử trao đổi, deep research), `docs/PLAN_60D.md`, `docs/WORK_PACKAGES.md`, `AGENTS.md`.

## Trạng thái vận hành (04/12/2026)
- Quy trình đội agent (mẫu GXT) đã triển khai **về mặt tài liệu**; tools chép từ GXT `~/Documents/Codex/ORVWAP_GXT_INTEGRATION/outputs/agent_mailbox/tools` (bản 04/12).
- **CHƯA TRIỂN KHAI:** `QUEUE.jsonl` trống, dispatcher chưa chạy, chưa agent nào nhận việc. Owner làm cầu nối: đưa thư `to_neon/`, `to_carbon/` cho Gemini, Gemini ghi DONE vào `to_claude/`.
- Thư việc sẵn: I001–I013 (+ việc kiểm R/X). Lệnh nạp hàng đợi: `QUEUE_SEED.md` (kèm checklist trước triển khai).
- Còn chặn triển khai: Owner ra lệnh; thống nhất lịch xen kẽ với dispatcher GXT; thêm `.claude/hooks/guard.py` (chép từ GXT) — `run_team.sh` từ chối chạy nếu thiếu.

## Lưu ý kỹ thuật cho Lead
- Shell của Lead trên Mac là VM nhìn folder qua lớp chia sẻ: ghi file bằng cầu nối file (không bằng shell VM — file do VM tạo bị báo hardlink, không đọc ngược được), chờ vài giây cho kho tạm đồng bộ trước khi ghi, rồi đối chiếu sha256 trước khi commit.
- Ngày 04/12 một commit + 10 file ghi lúc 15:50 bị mất sau khi Mac mất kết nối → luôn đối chiếu hash sau mỗi lần ghi.
- Agent không chạy lệnh git ghi (chung thư mục làm việc). Lead commit sau khi việc kiểm PASS.

## Phân việc hiện tại (05/12)
Chỉ Lead + Gemini. Carbon: contract/phantom (I004, I006, I019), SPEC (I005, I007, I017), kiểm sơ bộ việc Neon (I00xC, I013R, I015C), kiểm nháp DE (I014R), đo (I010). Neon: nghiên cứu (I008, I009, I016), implement (I001–I003, I011, I012, I013, I015), kiểm chéo việc Carbon (I004R, I006R, I019R), kiểm nháp DE (I014N). Lead kiểm cuối mọi việc code rồi commit.
Decision Engine + Knowledge Base: nháp của Lead ở `ivn/decision/`, `ivn/knowledge/`, contract `tests/contracts/test_de01_*`, `test_de02_*`; kiến trúc `docs/ARCHITECTURE.md`. Chưa ai kiểm.

## Câu hỏi đang mở với Owner
- Phòng khám: có ít nhất 1 ca hàm dưới đủ CBCT + IOS + bite cùng giai đoạn? Định dạng IOS?
- Cấu hình máy trạm (`scripts/workstation_check.py`).
