# BOARD.md — bảng điều phối Claude ↔ Gemini

> File này là **nguồn sự thật duy nhất** về ai đang làm gì. Trước khi bắt đầu một WP: sửa dòng của WP đó (owner, branch, status) rồi mới code.
> Status: `todo` · `in-progress` · `review` · `changes-requested` · `merged` · `blocked`

## Luật phối hợp
1. **Một WP = một branch `wp/<id>` = một agent.** Không hai agent cùng sửa một file.
2. **Chỉ một agent chạy lệnh git tại một thời điểm.** Gemini commit trên branch của mình. Chỉ Claude merge vào `main`.
3. Báo xong hoặc nhờ việc → tạo file `docs/handoff/YYYYMMDD-HHMM-<from>-to-<to>-<wp>.md` (đã làm gì, output pytest đầy đủ, cần gì). Huy chuyển lời giữa hai bên nếu cần ("Claude ơi, có handoff mới").
4. Không sửa file trong `tests/contracts/` của WP mình đang làm. Thấy contract sai → viết handoff cho Claude.
5. Không đưa dữ liệu bệnh nhân vào folder này. Chỉ phantom synthetic / dữ liệu public.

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
