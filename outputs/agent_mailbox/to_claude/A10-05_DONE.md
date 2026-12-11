# A10-05 + A11-02 DONE — Đăng ký IOS ↔ CBCT (BSP-M4-01/02/04)
- `team/A10-05` từ HEAD thực tế `a426f8b`. Kiểm thử synthetic. R46/R16 thật và Qt tương tác trên máy trạm còn chờ.
- Bước 4 hỗ trợ triplet P-01 mặc định, landmark và K19 thân răng → ICP. Mốc MRML tách fit/kiểm định, chỉnh 6-DOF và đo TRE/RMS/độ ổn định tại tư thế khóa.
- `ivn/reg.py` nhận seed/fixed pose tùy chọn và giữ mốc drift Kabsch. `shell_logic.py` giữ chặn duyệt khi QC thiếu/lỗi. Preset tách quan sát BSR với ngưỡng IVN synthetic, luôn cần bác sĩ xác nhận.
- Pytest .venv đích `93 passed, 1 skipped in 45.43s`. Toàn bộ test Slicer `157 passed, 1 skipped in 44.85s` (VTK vắng trong .venv).
- Python 3.9 Slicer + VTK thật `19 passed in 8.34s`. Dùng `python-real` với env launcher vì `PythonSlicer` báo lỗi executable.
- Smoke MRML synthetic với stub Qt đạt đặt mốc, preview, TRE sau chỉnh tay và cleanup. GUI macOS dừng tại pasteboard.
- Portability `OK: 0 portability violations found.` Full `pytest -q` `2826 passed, 22 skipped, 44 warnings in 1712.75s`.
- Lead thêm `from .reg_panel import attach_reg_panel` và `attach_reg_panel(self, layout)` trong nhánh Bước 4 của `main_shell.py`. Hook gọi `register_reg_step`.

| TRE synthetic | Giải tích (mm) | Đo được (mm) |
|---|---:|---:|
| Triplet + ICP | 0 | 9.37e-15 |
| Landmark + ICP | 0 | 1.33e-15 |
| Chỉnh tay dịch (0.3, 0.4, 0) | 0.5 | 0.5000000000000014 |
