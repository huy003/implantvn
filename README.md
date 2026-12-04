# ImplantVN (internal research prototype — NOT for clinical use)

Agent-first repo. Đọc theo thứ tự: `AGENTS.md` → `docs/PLAN_60D.md` → `docs/WORK_PACKAGES.md`.

```bash
pip install -r requirements.txt
pytest -q                         # 23 passed, 7 xfailed (contract WP-13, WP-01b chờ implement)
python3 -I scripts/run_poe.py poe_out   # PoE hình học trên phantom SYNTHETIC
```

Máy trạm Windows: `python scripts/workstation_check.py` (hoặc qua Python của Slicer, xem đầu file) → gửi `workstation_report.json`.

Mọi kết quả trong repo hiện là **synthetic**. Chưa có gì chạy trên ca bệnh nhân.
