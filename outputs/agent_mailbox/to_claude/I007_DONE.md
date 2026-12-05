# I007 DONE — A9-01 / WP-03 (SPEC vỏ Slicer extension)
- Branch: `wp/A9-01` (worktree `implantvn-wt/A9-01`). Model tier: `pro` (Carbon SPEC role). Mức kiểm chứng: **spec/design** (chưa chạy trên Slicer Windows thật).
- File tạo mới: `docs/specs/WP03_slicer_shell_SPEC.md` (không sửa file code nào).
- Cấu trúc `slicer/ImplantVN/`: `ImplantVN.py` (`ScriptedLoadableModule`), tách Widget/Logic/MRML bridge/reslice/layers/jobs, 0 logic trong UI — gọi `ivn.*`; không cài đè numpy của Slicer (chờ `workstation_report.json`).
- Quy trình 9 bước tiếng Việt (F01–F14): (1) Nhập & QC → (2) Pano/FDI (`pano.py`) → (3) Phân đoạn (xương/răng/canal/xoang tách lane) → (4) Ghép IOS–Bite → (5) Đo xương & Form F06 (cấm D1–D4/HU) → (6) Mão ảo & khớp tĩnh → (7) Ứng viên & mô phỏng ghép/xoang → (8) So sánh & chốt (chừa slot `I017` `WP16b_decision_panel_SPEC.md`) → (9) Tư vấn & xuất báo cáo.
- Cổng `ivn.review.ReviewGraph`: ánh xạ `depends_on`, kiểm tra `ALLOWED`/`upstream`, chặn AI/agent `approved`, gọi `new_version` lan truyền `superseded`, khóa Bước 9 tới khi `can_render("report_bundle")=True`; gắn nhãn `[AI tạo]` vs `[Bác sĩ đã sửa]`.
- Hai chế độ: Bác sĩ (đủ edit/duyệt) vs Tư vấn Bệnh nhân (read-only, chỉ `approved`, chi phí `ivn.cost`, lời giải thích qua `ivn.report_guard`, watermark mô phỏng); 10 lớp bật/tắt + reslice theo trục implant (`CBCT_LPS` ↔ `RAS` chỉ qua `ivn.frames`).
- Tương thích Windows x64 + macOS ARM64 (`pathlib.Path`, UTF-8, font Qt/VTK tiếng Việt, job nền non-blocking, crop ROI 16 GB RAM), giữ mọi ngưỡng mở là `THAM_SO_MO`, kèm checklist 10 mục cho bác sĩ kiểm thử trên máy trạm Windows.
- Lệnh kiểm lại:
```bash
cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A9-01 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q
```
- Kết quả pytest: `85 passed in 2.53s`.
TIẾP: Lead đọc và chốt WP03_slicer_shell_SPEC.md để mở A9-04 và A9-05 (I017)
