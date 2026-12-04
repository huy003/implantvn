# ImplantVN (internal research prototype — NOT for clinical use)

Agent-first repo. Gemini: đọc `GEMINI_START.md` trước. Thứ tự chung: `AGENTS.md` → `docs/PLAN_60D.md` → `docs/WORK_PACKAGES.md`.

```bash
pip install -r requirements.txt
pytest -q                         # 54 passed, 12 xfailed (contract WP-13, WP-01b, WP-01c chờ implement; DE-01/02 = nháp Decision Engine chờ kiểm)
python3 -I scripts/run_poe.py poe_out   # PoE hình học trên phantom SYNTHETIC
```

Máy trạm Windows: `python scripts/workstation_check.py` (hoặc qua Python của Slicer, xem đầu file) → gửi `workstation_report.json`.

Mọi kết quả trong repo hiện là **synthetic**. Chưa có gì chạy trên ca bệnh nhân.
