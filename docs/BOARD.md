> **LỖI THỜI (05/12/2026):** Thay bằng `TASK_BOARD.md`. Nguồn chính thức: `PROJECT_CONTEXT.md`, `TASK_BOARD.md`, `CURRENT_STATE.md`. Giữ file này để tra cứu lịch sử.

# BOARD.md — bảng điều phối Claude ↔ Gemini

> **ĐÃ THAY THẾ (04/12/2026):** phối hợp chuyển sang mailbox kiểu GXT tại `outputs/agent_mailbox/` (QUEUE.jsonl + dispatcher). Bảng lane bên dưới chỉ còn để tham khảo; nguồn sự thật là `QUEUE.jsonl`, `ARCHITECT_TASK.md`, `DECISIONS.md`.

> File này là **nguồn sự thật duy nhất** về ai đang làm gì. Trước khi bắt đầu một WP: sửa dòng của WP đó (owner, branch, status) rồi mới code.
> Status: `todo` · `in-progress` · `review` · `changes-requested` · `merged` · `blocked`

## Luật phối hợp
1. **Một WP = một branch `wp/<id>` = một agent.** Không hai agent cùng sửa một file.
2. **Chỉ một agent chạy lệnh git tại một thời điểm.** Gemini commit trên branch của mình. Chỉ Claude merge vào `main`.
3. Báo xong hoặc nhờ việc → tạo file `docs/handoff/YYYYMMDD-HHMM-<from>-to-<to>-<wp>.md` (đã làm gì, output pytest đầy đủ, cần gì). Huy chuyển lời giữa hai bên nếu cần ("Claude ơi, có handoff mới").
4. Không sửa file trong `tests/contracts/` của WP mình đang làm. Thấy contract sai → viết handoff cho Claude.
5. Không đưa dữ liệu bệnh nhân vào folder này. Chỉ phantom synthetic / dữ liệu public.

## 7 lane cho sub-agent Gemini (mỗi lane một sub-agent, không đụng file lane khác)

| Lane | Việc / WP | Model gợi ý | Mở khi |
|---|---|---|---|
| L1 | Ingest & hồ sơ ca — WP-01b, WP-01c | Neon (Orchestrator: Neon plan + Hydrogen execute) | **Mở ngay** |
| L2 | Chi phí + báo cáo — WP-13 → WP-14a/b/c | Hydrogen | **Mở ngay** (WP-13) |
| L3 | Slicer UI shell — WP-03, WP-02, WP-06 | Neon | **Mở ngay** (theo spec, chưa có contract tự động) |
| L4 | Phân đoạn — WP-04a, WP-04b | Neon | Khi Claude xong WP-04bc |
| L5 | Registration IOS–CBCT — WP-07 | **Carbon** | Khi Claude xong WP-07c |
| L6 | Mão răng — WP-08 | Neon | Khi có contract WP-08 |
| L7 | Planner + phương án — WP-09, WP-12 | **Carbon** | Khi Claude xong WP-09c |
| Review | Cross-review diff lane khác trước khi gửi Claude | **Carbon** | Luôn — không review code của chính lane mình |

Lane chưa "mở" thì **không bật sub-agent** — code khi chưa có contract sẽ phải làm lại.

## Work packages

| WP | Việc | Owner | Branch | Status | Ghi chú |
|---|---|---|---|---|---|
| WP-13 | Chi phí deterministic (`ivn/cost.py`) | Gemini | wp/13 | todo | Contract: `tests/contracts/test_wp13_cost.py` |
| WP-01b | QC mesh IOS/bite (`ivn/mesh_qc.py`) | Gemini | wp/01b | todo | Contract: `tests/contracts/test_wp01b_mesh_qc.py` |
| WP-01c | Case store + quét định danh DICOM (`ivn/case_store.py`) | Gemini | wp/01c | todo | Contract: `tests/contracts/test_wp01c_case_store.py` |
| WP-07c | Contract + phantom IOS cho registration | Claude | — | in-progress | Xong thì mở WP-07 cho Gemini |
| WP-09c | Contract planner implant | Claude | — | todo | |
| WP-04bc | Contract + phantom xoang | Claude | — | todo | |
| WP-00 | Chạy `scripts/workstation_check.py` trên máy trạm | Huy | — | todo | Gửi `workstation_report.json` |
