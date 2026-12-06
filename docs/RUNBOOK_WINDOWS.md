# Hướng dẫn cài đặt & kiểm tra ImplantVN trên máy trạm Windows (x64)

> Tài liệu thao tác từng bước cho Huy trên máy trạm Windows x64 tại phòng khám.
> **Nguyên tắc an toàn dữ liệu:** Tuyệt đối **KHÔNG** đưa file bệnh nhân (DICOM CBCT, file quét răng STL/PLY/OBJ, ảnh chụp, tên/ngày sinh bệnh nhân) lên GitHub, vào thư mục `logs\`, hoặc gửi vào chat/Claude/Colab.

---

## Bước 1 — Chuẩn bị phần mềm trên Windows

Kiểm tra máy đã cài đủ 3 phần mềm sau:

1. **Git for Windows** (tải tại `https://git-scm.com/download/win`, chọn bản 64-bit).
2. **Python 64-bit (3.9 – 3.12)** (khuyến nghị **Python 3.10, 3.11 hoặc 3.12** nếu dùng script cài tự động `setup_windows.ps1`; nhớ tick **Add python.exe to PATH** khi cài).
3. **3D Slicer (5.8 hoặc 5.10)** (tải tại `https://download.slicer.org/`).

Mở **PowerShell** và kiểm tra nhanh:

```powershell
git --version
python --version
```

---

## Bước 2 — Tải mã nguồn từ GitHub (KHÔNG chép `.venv` từ Mac)

> **Cảnh báo:** **KHÔNG BAO GIỜ** chép thư mục `.venv` từ MacBook sang Windows (file chạy của Mac không chạy được trên Windows). Luôn `git clone` hoặc `git pull` mã nguồn sạch rồi tạo `.venv` mới trên Windows.

Mở **PowerShell**, chuyển tới thư mục làm việc (ví dụ `C:\implant`) và clone repo private:

```powershell
mkdir C:\implant -Force
cd C:\implant
git clone https://github.com/huy003/implantvn.git
cd implantvn
```

Nếu đã clone sẵn từ trước, chỉ cần cập nhật code mới nhất:

```powershell
cd C:\implant\implantvn
git pull origin main
```

---

## Bước 3 — Tạo môi trường Python sạch (`.venv`) trên Windows

### Cách A (khuyến nghị, tự động — khi có Python 3.10 – 3.12)

Chạy trong **PowerShell** tại thư mục gốc repo (`C:\implant\implantvn`):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

Script sẽ tự tạo `.venv`, nâng cấp `pip`, cài các thư viện trong `requirements.txt`, và chạy thử `pytest -q`.

### Cách B (thủ công — dùng được cho cả Python 3.9 lẫn 3.10–3.12)

Nếu `setup_windows.ps1` báo thiếu Python >= 3.10 (ví dụ máy đang cài Python 3.9) hoặc cần chạy từng lệnh:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> Ghi chú: Nếu chỉ muốn chạy nhanh bộ test sau khi đã có `.venv`, có thể chạy file batch trong Command Prompt (`cmd`) hoặc PowerShell: `scripts\run_tests_windows.bat`.

---

## Bước 4 — Kiểm tra cấu hình máy trạm (`workstation_check.py` / A10-04)

Chạy lệnh sau bằng Python trong `.venv` (chỉ đọc thông số CPU, RAM, GPU, ổ đĩa; **không đọc dữ liệu bệnh nhân**):

```powershell
.\.venv\Scripts\python.exe scripts\workstation_check.py
```

Kết quả được lưu tại `scripts\workstation_report.json`.

**Khuyến nghị chạy thêm bằng Python của 3D Slicer** (để kiểm tra xem Slicer đã cài `DentalSegmentator` và `SegmentEditorExtraEffects` chưa; thay `<TenNguoiDung>` và phiên bản Slicer đúng theo máy của bạn):

```powershell
& "$env:LOCALAPPDATA\slicer.org\Slicer 5.8.1\Slicer.exe" --no-main-window --python-script scripts\workstation_check.py
```

*(Nếu cài Slicer cho toàn máy trong `C:\Program Files\Slicer 5.8.1\Slicer.exe` hoặc Slicer 5.10, đổi đường dẫn cho đúng vị trí thực tế.)*

---

## Bước 5 — Chạy kiểm tra toàn bộ bằng 1 lệnh (`run_all_checks.py`)

Chạy một lệnh duy nhất để kiểm tra:
- Phiên bản hệ điều hành, Python, commit git, `numpy`, `scipy`, `pydicom`, `matplotlib`, `pytest`
- Toàn bộ bài test (`tests` và `slicer/ImplantVN/tests`)
- Bộ quét tương thích đa nền tảng (`scripts/check_portability.py` trên `ivn`, `scripts`, `slicer`)

```powershell
.\.venv\Scripts\python.exe scripts\run_all_checks.py --out logs\check_report.json
```

Xem bảng tóm tắt in ra màn hình:
- Nếu dòng cuối là `OVERALL: PASS` (mã thoát `0`) → toàn bộ test và kiểm tra đa nền tảng đều đạt.
- Nếu có mục `[FAIL]` (mã thoát khác `0`) → file `logs\check_report.json` vẫn được ghi ra (đã tự động xóa tên người dùng và đường dẫn thư mục cá nhân, không chứa dữ liệu bệnh nhân) để gửi về Mac kiểm tra.

*(Tùy chọn: nếu muốn bỏ qua phần test Slicer khi kiểm nhanh, thêm `--skip-slicer-tests`.)*

---

## Bước 6 — Đóng gói log sạch không PHI (`collect_logs.py`)

Chạy lệnh sau để gom cấu hình máy, commit git, danh sách gói Python, `scripts\workstation_report.json`, và `logs\check_report.json` thành một file `.zip`:

```powershell
.\.venv\Scripts\python.exe scripts\collect_logs.py --out logs\
```

> **NHẮC LẠI BẮT BUỘC — ZERO PHI:**
> - **TUYỆT ĐỐI KHÔNG** chép file DICOM (`.dcm`, `.dicom`), mesh răng (`.stl`, `.ply`, `.obj`), volume (`.nii`, `.nrrd`), ảnh (`.png`, `.jpg`) hay bất kỳ file nào trong thư mục `cases\` vào `logs\`.
> - `collect_logs.py` có lớp chặn tự động (chỉ cho phép file chữ thuần như `.txt`, `.log`, `.json`, `.md`, chặn thư mục `cases\` và chặn header `DICM`), nhưng Huy vẫn phải kiểm tra mắt thường danh sách file được in ra sau `+ Included files:` trước khi gửi.

File zip tạo ra có dạng: `logs\<yyyymmdd-hhmm>-<commit>.zip` (ví dụ `logs\20261206-1630-912758e.zip`).

---

## Bước 7 — Gửi file zip về Mac cho Claude kiểm tra

1. Chép file `logs\<yyyymmdd-hhmm>-<commit>.zip` từ máy Windows sang máy Mac (qua USB nội bộ hoặc Drive nội bộ, **chỉ chép file zip log sạch**).
2. Đặt file zip vào đúng thư mục trên MacBook:
   `~/Desktop/implant/implantvn/inbox/windows_logs/`
3. Nhắn Claude trên Mac: *"Đã chạy kiểm tra trên Windows và chép log vào `inbox/windows_logs/<ten_file>.zip`, kiểm tra giúp anh."*

---

## Bước 8 — Xử lý lỗi thường gặp

| Triệu chứng / Lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| PowerShell báo đỏ: `cannot be loaded because running scripts is disabled on this system` | Chính sách `ExecutionPolicy` mặc định của Windows chặn chạy file `.ps1` | Dùng đúng lệnh có `-ExecutionPolicy Bypass`: `powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1` |
| Bên trong 3D Slicer báo `No module named 'matplotlib'` khi xuất báo cáo PDF | 3D Slicer 5.8 và 5.10 **không** đóng gói sẵn `matplotlib` mặc định (chỉ cần khi xuất PDF) | Trong Python Console của 3D Slicer chạy đúng 1 dòng: `slicer.util.pip_install("matplotlib")` |
| `pydicom` trên 3D Slicer 5.8/5.10 là bản `2.4.4` (hoặc code báo lỗi API `pydicom 3`) | Cả Slicer 5.8 và 5.10 đều đóng gói cố định `pydicom==2.4.4` (và Slicer 5.8 dùng Python 3.9.10 + `numpy 1.26.4`) | **Không** cài đè `pydicom` hoặc `numpy` bên trong Slicer; giữ nguyên bản đi kèm Slicer. Trong `.venv` ngoài Slicer dùng `requirements.txt` (`pydicom>=2.4`) và gửi log cho Claude nếu gặp lỗi tương thích `pydicom 2.4` |
| `setup_windows.ps1` báo `Python >= 3.10 not found` dù máy có Python 3.9 | Script `.ps1` kiểm tra Python >= 3.10 | Dùng **Cách B** ở Bước 3 (`python -m venv .venv` rồi `pip install -r requirements.txt`) |
| `python` mở Microsoft Store thay vì Python thật | Alias của Windows Store chưa tắt | Thử dùng `py -3` thay cho `python`, hoặc tắt alias `python.exe` trong *Settings → Apps → Advanced app settings → App execution aliases* |
