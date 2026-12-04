# ImplantVN (internal research prototype — NOT for clinical use)

Mọi agent đọc `PROJECT_CONTEXT.md` trước (rồi `AGENTS.md`, `ENVIRONMENT.md`, `TASK_BOARD.md`). Prompt cho Antigravity: `ANTIGRAVITY_PROMPTS.md`. Tiến độ thật: `CURRENT_STATE.md`.

```bash
pip install -r requirements.txt
pytest -q                         # 85 passed (05/12; DE-01/02 = nháp Decision Engine chờ kiểm)
python3 -I scripts/run_poe.py poe_out   # PoE hình học trên phantom SYNTHETIC
```

Máy trạm Windows: `python scripts/workstation_check.py` (hoặc qua Python của Slicer, xem đầu file) → gửi `workstation_report.json`.

Mọi kết quả trong repo hiện là **synthetic**. Chưa có gì chạy trên ca bệnh nhân.
