# RUNBOOK_SLICER.md — Hướng dẫn nạp thử `ImplantVN` trong 3D Slicer (A9-09)

> Dành cho **Huy** thực hiện mốc **A9-09** trên **3D Slicer 5.8 / 5.10** (macOS và máy trạm Windows).
> Toàn bộ kiểm thử dùng **phantom synthetic**, **TUYỆT ĐỐI KHÔNG nạp hoặc gửi dữ liệu bệnh nhân thật**.
>
> Lưu ý gói sẵn trong Slicer 5.8 / 5.10: có sẵn `numpy` (`1.26.4` ở 5.8, `2.0.2` ở 5.10) và `pydicom==2.4.4`; **không tự ý cài đè** `numpy` hay `pydicom` của Slicer.

---

## Bước 1 — Thêm `slicer/ImplantVN` vào 3D Slicer

1. Mở **3D Slicer** (5.8 hoặc 5.10).
2. Vào menu:
   - **Windows / Linux:** `Edit` → `Application Settings` → `Modules`
   - **macOS:** `Slicer` (hoặc `Edit`) → `Settings...` (`Application Settings`) → `Modules`
3. Tại mục **Additional module paths**, bấm **Add** và chọn thư mục `<repo>/slicer/ImplantVN` (ví dụ `~/Desktop/implant/implantvn/slicer/ImplantVN` trên Mac, hoặc `C:\implant\implantvn\slicer\ImplantVN` trên Windows).
4. Bấm **OK** → **Restart** 3D Slicer (bắt buộc khởi động lại để Slicer đăng ký module).

---

## Bước 2 — Mở module `Dental → ImplantVN` & kiểm tra lỗi nạp

1. Sau khi Slicer khởi động lại, ở thanh chọn module trên cùng, vào **`Dental` → `ImplantVN`** (hoặc tìm `ImplantVN` bằng kính lúp `Ctrl+F` / `Cmd+F`).
2. Kiểm tra giao diện module:
   - Có hiển thị cảnh báo lâm sàng ở đầu panel, ô nhập mã bác sĩ, chế độ **Bác sĩ / Tư vấn Bệnh nhân**, quy trình 9 bước (F01–F14) và phần Step 2 (F02 Pano & FDI).
3. Mở **Python Interactor** (`View` → `Python Interactor`, hoặc phím tắt `Ctrl+3` trên Windows / `Cmd+3` trên Mac) và kiểm tra xem có dòng traceback màu đỏ nào xuất hiện lúc mở module hay không.

---

## Bước 3 — Chạy `scripts/slicer_smoke.py` trong Python Console của Slicer

Dán **1 dòng** tương ứng với hệ điều hành vào **Python Interactor** của 3D Slicer (sửa đường dẫn repo nếu bạn đặt ở thư mục khác):

### Trên macOS
```python
from pathlib import Path; p = Path.home() / "Desktop" / "implant" / "implantvn"; exec((p / "scripts" / "slicer_smoke.py").read_text(encoding="utf-8"), {"__name__": "__main__"})
```

### Trên Windows
```python
from pathlib import Path; p = Path(r"C:\implant\implantvn"); exec((p / "scripts" / "slicer_smoke.py").read_text(encoding="utf-8"), {"__name__": "__main__"})
```
*(Nếu trên Windows bạn clone vào Desktop thì dùng `p = Path.home() / "Desktop" / "implant" / "implantvn"`.)*

*(Tùy chọn chạy bằng dòng lệnh `PythonSlicer` / `Slicer` không mở cửa sổ:)*
- macOS / Windows: `PythonSlicer scripts/slicer_smoke.py --repo <duong-dan-repo>`

### Kết quả mong đợi
Script sẽ chạy tuần tự 6 bước trên phantom synthetic (không chạm dữ liệu thật, tự xóa file tạm sau khi chạy):
- `[PASS] env_info: ...` (in phiên bản Slicer, Python, `numpy`, `scipy`, `pydicom`, trạng thái `matplotlib`)
- `[PASS] sys_path_setup: ...`
- `[PASS] import_module: ...`
- `[PASS] pano_step_phantom: target_site_fdi=46 | review_status=draft_ai | ...`
- `[PASS] decision_panel_phantom: ... | ai_rejected=claude-3 | committed=SYNTHETIC-REVIEWER-1 | kb.verify()=ok`
- `[PASS] slicer_registration_check: ImplantVN is registered and discoverable in Slicer module manager`
- Dòng cuối: **`PASS: 6/6`**

Nếu `slicer_registration_check` báo `[FAIL]`, kiểm tra lại Bước 1 (đã Add đúng `slicer/ImplantVN` và đã **Restart** Slicer chưa).

---

## Bước 4 — Tùy chọn: cài `matplotlib` CHỈ KHI cần test xuất báo cáo PDF

Mặc định 3D Slicer 5.8/5.10 **không** đóng gói sẵn `matplotlib`. Script `slicer_smoke.py` vẫn **PASS** toàn bộ lõi mà không cần `matplotlib`.

Chỉ chạy lệnh sau trong **Python Interactor** của Slicer nếu bạn muốn kiểm thử thêm bước xuất PDF (`ivn/report_pdf.py`):
```python
slicer.util.pip_install("matplotlib")
```
*(Không chạy `pip install numpy` hay `pip install pydicom` bên trong Slicer.)*

---

## Bước 5 — Thu thập kết quả gửi lại Claude (ZERO dữ liệu bệnh nhân)

Trước khi gửi, kiểm tra lại để đảm bảo **không có tên bệnh nhân, file DICOM, ảnh CBCT/Pano thật, hay mesh thật**. Gửi 3 thứ sau cho Claude:

1. **Toàn bộ output trong Python Interactor** sau khi mở `Dental → ImplantVN` và chạy `scripts/slicer_smoke.py` (kèm chụp màn hình nếu UI bị vỡ layout/font tiếng Việt).
2. **`scripts/workstation_report.json`** (sinh ra khi chạy `scripts/workstation_check.py` trên máy trạm — xem `ENVIRONMENT.md`).
   - Chạy nhanh trong Python Interactor nếu chưa có:
     ```python
     from pathlib import Path; p = Path.home() / "Desktop" / "implant" / "implantvn"; exec((p / "scripts" / "workstation_check.py").read_text(encoding="utf-8"), {"__name__": "__main__", "__file__": str(p / "scripts" / "workstation_check.py")})
     ```
     *(trên Windows thay `p = Path(r"C:\implant\implantvn")` nếu đặt ở ổ `C:` — lưu ý `workstation_check.py` có gọi `slicer.util.exit(0)` nên sẽ đóng Slicer sau khi ghi xong `scripts/workstation_report.json`)*.
3. **Slicer Application Log:** trong Slicer vào `Help` → `Report a bug` → chép nội dung log của phiên hiện tại (hoặc mở thư mục log của Slicer), xóa nếu có tên thư mục cá nhân nhạy cảm rồi gửi kèm.
