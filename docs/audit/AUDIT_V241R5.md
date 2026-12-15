# AUDIT V2-41 vòng 5 — `278d4c6..bb84be6`

VERDICT: PASS

Phạm vi: vá `P1-4` (nhánh `imp_plan == selected_plan` bỏ qua EKB) và `P2` tài liệu (`ekb.jsonl`). Mức kiểm chứng: **synthetic + 2 ca mẫu `real_lower`/`real_upper` trong PythonSlicer (macOS)**. Chưa chạy Windows, chưa nghiệm thu lâm sàng.

## Findings

- **P0: không có.**
- **P1: không có.** `P1-4` đã đóng.
- **P2: không có.** Docstring `ivn/report_pdf.py:1960` và `V2-41_DONE.md` đều ghi `ekb.jsonl` (khớp `KnowledgeBase.for_case`).
- Ghi nhận (không phải lỗi): ca có KB hợp lệ nhưng **xóa ghi chú** `last_hash=` bị chặn vì `_verify_ekb_plan_record` bắt buộc hash 64-hex trong `notes`. Đây là fail-closed chặt hơn yêu cầu.

## 1. Phạm vi diff

`git diff --stat 278d4c6..bb84be6`: `ivn/report_data.py` (+59), `ivn/report_pdf.py` (1 dòng docstring), `outputs/agent_mailbox/to_claude/V2-41_DONE.md`, `tests/test_v2_41_report_drill_pdf.py` (+93). Không đụng G1–G3, `config/`, `tests/contracts/`.
`git merge-tree --write-tree main HEAD` → `eb9cf769122b2791e408b01970797290c46d4e1a`, exit 0, không xung đột.

Logic mới (`ivn/report_data.py`): `ekb_required = knowledge_base_path is not None or (review_status == "approved" and notes chứa "last_hash=" hoặc "EKB")`. Khi `ekb_required`, cả nhánh early-return `bad is None` lẫn cuối hàm đều gọi `_verify_ekb_plan_record` (cho phép `accepted`/`edited`); nhánh `imp != selected` chỉ nhận `edited`. Thiếu `imp_plan`/`selected_plan`/`sel` khi `ekb_required` → `GuideError`.

## 2. Phản ví dụ (probe độc lập `scratch/probe_r5.py`, ngoài pytest)

`ivn.__file__` = `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V241R5/ivn/__init__.py`. Mọi lỗi đều là `ReportPDFError` "Chứng cứ EKB không hợp lệ…", không sinh PDF.

Ca `accepted` (R46-like), tất cả đạt kỳ vọng:
- control auto / api: render OK (không false positive).
- sửa 1 byte `ekb.jsonl`: `auto`, `explicit`, `api` → đều chặn; thêm biến thể ghi chú xóa sạch (`api`, `auto`) → chặn.
- KB giả chỉ có `{"hash": ...}` → chặn.
- hash của ca khác trong ghi chú → chặn.
- đổi đồng thời `implant` + `options[].plan` sang X 0.25 (auto, api) → chặn.
- ghi chú `EKB…last_hash=` không có KB; ghi chú chỉ `last_hash=` không có KB → chặn.
- xóa `ekb.jsonl` (auto) → chặn.
- ca bình thường không liên quan EKB → render OK.

Ca `edited` (R16-like): bothX (api/auto), KB giả, hash sai, tamper (auto/explicit/api/notes-cleared), thiếu KB, xóa KB, **R16 hoàn nguyên Y 0.25→0 (api, auto)** → 100% chặn.

Kết quả probe: 29/33 khớp kỳ vọng. 4 mục lệch đều do **lỗi dựng ca của probe**, không phải lỗi bản vá: (a) 2 control `edited` — probe dựng sai (đổi option plan nên không còn khớp `base_candidate` trong EKB; đối chứng đúng nằm ở e2e R16 bên dưới); (b) 2 mục "notes cleared + KB hợp lệ" kỳ vọng render nhưng bị chặn (xem ghi nhận fail-closed ở trên).

## 3. Kiểm thử

- 22 tệp pytest (`-q -n 1`, qua `resource_guard.py --kind python --wait`): `549 passed in 112.18s (0:01:52)`; gồm `tests/e2e/test_e2e_r46_r16.py` (R16 `edited`, R46 `accepted`) sạch.
- `PythonSlicer scripts/slicer_report_drill_pdf_check.py`:
  - `[V2-41] real_lower PythonSlicer PASS pdf=11693B lines=44 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=9959B real_export=BLOCKED ReviewGraph=unchanged`
  - `[V2-41] real_upper PythonSlicer PASS pdf=11509B lines=44 steps=3 depth=17.0/17.5mm ESTIMATED blocked_pdf=9779B real_export=BLOCKED ReviewGraph=unchanged`
- `check_portability.py`: `OK: 0 portability violations found.`
- `check_windows_readiness.py`: `Windows readiness: 256 files, 0 findings (advisory)`
- `check_wp_gate.py --wp V2-41 --base 112f7aa`: `OK: WP V2-41 passed anti-shortcut & anti-overfit gate.`

## 4. Ranh giới

Đã kiểm: diff, merge-tree, các phản ví dụ R4 + biến thể mới, 22 tệp pytest, 2 ca mẫu PythonSlicer, các cổng.
Chưa kiểm: full 6150 test, Slicer GUI, Windows, nghiệm thu lâm sàng, ghi chú viết thường `ekb` (không kích hoạt `ekb_required`, nhưng khi không có KB thì cũng không có chứng cứ nào để giả mạo; nếu KB tồn tại ở đường auto hoặc truyền tường minh thì vẫn bị kiểm).
