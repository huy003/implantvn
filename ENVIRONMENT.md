# ENVIRONMENT.md — phát triển trên Mac, vận hành trên Windows, Colab bổ sung

**Mọi agent phải biết ngay từ đầu: code viết trên macOS ARM64, đích vận hành chính là Windows x64 (máy trạm phòng khám).**

## 1. Ba môi trường

| | MacBook Pro M1 16 GB | Máy trạm Windows (phòng khám) | Google Colab |
|---|---|---|---|
| Vai | Phát triển | Vận hành + kiểm thử chính | GPU bổ sung |
| Làm | Claude, Antigravity, code, git, unit test, phantom synthetic, logic Python/geometry/interface, UI trong phạm vi hỗ trợ | 3D Slicer, DentalSegmentator + pretrained model, CUDA nếu có, CBCT thật, registration, hình học nặng, workflow tích hợp, chuyên gia kiểm | Thử model, benchmark, fine-tune khi cần, dữ liệu public/synthetic |
| Không | Inference GPU chính; tối ưu riêng cho Apple Silicon; dữ liệu bệnh nhân | Agent truy cập từ xa vào dữ liệu thật | Bất kỳ file bệnh nhân nào; là điều kiện bắt buộc để hệ thống chạy |
| Cấu hình | Đã biết | **CHƯA XÁC NHẬN** (GPU, VRAM, RAM, phiên bản Slicer) → chờ `workstation_report.json` | Theo gói của Huy |

## 2. Luật cross-platform (agent nào vi phạm → reject)
1. `pathlib.Path` cho mọi đường dẫn; không hardcode `/Users/...`, `~/Desktop`, `C:\...` trong `ivn/`; không giả định phân biệt hoa/thường.
2. Mở file văn bản luôn `encoding="utf-8"`; JSON `ensure_ascii=False`; không dựa vào `\n` của hệ.
3. Không dùng thư viện chỉ có trên Mac (vd `pyobjc`, Metal/MPS bắt buộc) trong module chạy trên Windows. MPS chỉ là backend tùy chọn khi dev.
4. **Backend tính toán tách lớp:** module AI nhận `device` từ config (`"cpu" | "cuda" | "mps"`), mặc định chọn theo phát hiện thực tế (`torch.cuda.is_available()`), không giả định GPU. Code hình học chỉ dùng numpy/scipy (CPU, chạy cả hai nền).
5. **Phiên bản Python & gói trong 3D Slicer:** code trong `ivn/` phải chạy được trên **Python 3.9** (Slicer 5.8 đi kèm Python 3.9.10 + numpy 1.26.4; Slicer 5.10 đi kèm 3.12.10 + numpy 2.0.2 — nguồn: `docs/research/I009_slicer_api_notes.md` §5). Kết quả kiểm chứng nguồn Slicer từ A10-07: cả **Slicer 5.8 (`v5.8.0`/`v5.8.1`)** (`https://github.com/Slicer/Slicer/blob/v5.8.1/SuperBuild/External_python-dicom-requirements.cmake`) và **Slicer 5.10 (`v5.10.0`)** (`https://github.com/Slicer/Slicer/blob/v5.10.0/SuperBuild/External_python-dicom-requirements.cmake`) đều đóng gói sẵn `pydicom==2.4.4`, và **KHÔNG** đóng gói sẵn `matplotlib` mặc định (`https://github.com/Slicer/Slicer/tree/v5.8.1/SuperBuild`, `https://github.com/Slicer/Slicer/tree/v5.10.0/SuperBuild`). Không dùng cú pháp chỉ có từ 3.10 (`match`, `zip(strict=)`, `dataclass(slots/kw_only)`, `X | Y` ngoài annotation khi thiếu `from __future__ import annotations`) và không dùng API chỉ có ở numpy 2 hoặc pydicom 3. Code chạy bên trong Slicer dùng **Python của Slicer** — phiên bản và numpy đi kèm trên máy phòng khám cần đọc từ `workstation_report.json` (CHƯA XÁC MINH); không cài đè numpy hay pydicom của Slicer. `requirements.txt` và `pyproject.toml` dùng ngưỡng tương thích (`requires-python = ">=3.9"`, `numpy>=1.26`, `scipy>=1.11`, `pydicom>=2.4`); `matplotlib>=3.8` là tùy chọn cho xuất báo cáo PDF (`ivn/report_pdf.py` lazy-import khi tạo PDF) — trong Slicer chỉ chạy `slicer.util.pip_install("matplotlib")` khi cần xuất PDF.
6. Không script chỉ-bash cho việc phải chạy trên Windows: script vận hành viết bằng Python (gọi được bằng Python của Slicer) hoặc có bản `.ps1`/`.bat`.
7. Không chép `.venv` từ Mac sang Windows. Mỗi máy tự tạo môi trường từ `requirements*.txt`.
8. Bộ nhớ: CBCT thật ~10⁸ voxel. Không cấp phát mảng float toàn volume khi chỉ cần một vùng (crop theo ROI/bbox). Mục tiêu chạy được trên máy 16 GB.

## 3. Script (trạng thái 05/12)
| Script | Nền | Trạng thái |
|---|---|---|
| `scripts/setup_mac.sh` | macOS | có — tạo `.venv`, cài requirements, chạy pytest |
| `scripts/workstation_check.py` | Windows (Python hoặc Python của Slicer) | có — thu cấu hình máy, KHÔNG đọc dữ liệu bệnh nhân; chưa được chạy |
| `scripts/setup_windows.ps1`, `scripts/run_tests_windows.bat` | Windows | **chưa có** → A10-01 |
| `scripts/collect_logs.py` (gói log không PHI: commit, pip freeze, workstation report, pytest output, traceback) | Windows/Mac | **chưa có** → A10-01 |
| `scripts/make_snapshot.py` (zip mã nguồn kèm hash commit, khi chưa có git remote) | Mac | **chưa có** → A10-01 |
| `scripts/check_portability.py` (quét hardcode path, encoding, thư viện chỉ-Mac) | cả hai | **chưa có** → A10-02 |

## 4. Đồng bộ code Mac → Windows
- **Khuyến nghị:** repo GitHub private (hiện repo chỉ có local, chưa có remote) → máy trạm `git pull` một commit cụ thể. Cần Huy quyết (xem `CURRENT_STATE.md` §thông tin thiếu).
- Dự phòng: `scripts/make_snapshot.py` tạo `implantvn-<commit>.zip`; chép bằng USB/Drive; máy trạm ghi lại hash commit trong log.

## 5. Log Windows → Mac (để agent phân tích, sửa)
1. Trên máy trạm: `python scripts\collect_logs.py --out logs\` → `logs/<yyyymmdd-hhmm>-<commit>.zip` gồm: commit, `pip freeze`/phiên bản Slicer, `workstation_report.json`, output pytest hoặc lệnh lỗi, traceback, config đã dùng (không đường dẫn chứa tên người), **không ảnh/DICOM/mesh bệnh nhân**.
2. Huy chép zip vào `~/Desktop/implant/implantvn/inbox/windows_logs/` (gitignore) và báo Lead/Gemini.
3. Tái lập lỗi = (commit, input synthetic hoặc mô tả input thật đã ẩn danh, config, phiên bản dependency). Lỗi chỉ lộ trên ca thật → ghi `defects_real_case` trong `docs/metrics.csv`.

## 6. Dữ liệu bệnh nhân
Chỉ nằm trên máy trạm (`cases/` đã gitignore). Không vào repo, prompt, log, Colab, ảnh trong PR. Tên file gốc có thể chứa tên bệnh nhân → đổi tên khi nhập (A1-02).

## Chạy test nhanh (song song, Lead 11/12/2026)
`pytest-xdist` trong nhóm `dev`: `python -m pytest -q -n auto --dist loadfile tests slicer/ImplantVN/tests` (Mac 10 lõi: 16 phút thay vì 30 phút, 3107 passed khi máy đang tải thêm việc khác). `--dist loadfile` giữ các test cùng file trên một worker. Python của Slicer không cần xdist; chạy tuần tự như cũ.

## Kernel C++17 tùy chọn (`ivn_bvh`, `ivn_selfint`)
Hai kernel C++17 không phụ thuộc thư viện ngoài (tải qua `ctypes`) tăng tốc đo khoảng cách chính xác (`ivn/mesh_offset.py`) và kiểm tra tự cắt chính xác (`ivn/mesh_selfint.py`). **Không commit binary (`.dylib`/`.dll`/`.so`) vào git.**

- **Build (tùy chọn, dùng compiler C++17 sẵn có: `clang++`/`g++` trên macOS/Linux, MSVC `cl.exe` hoặc MinGW `g++` trên Windows):**
  - Mặc định builder xuất vào thư mục tạm hệ thống (`$TMPDIR/ivn_bvh`, `$TMPDIR/ivn_selfint`). Để runtime tự phát hiện mà không cần biến môi trường, xuất vào `build/`:
    - `python native/ivn_bvh/build_bvh.py --out-dir native/ivn_bvh/build`
    - `python native/ivn_selfint/build_selfint.py --out-dir native/ivn_selfint/build`
  - `build_selfint.py` tự tắt FMA contraction (`-ffp-contract=off` / `/fp:precise`) để giữ biến đổi double-double chính xác.
- **Thứ tự tìm thư viện:**
  - `ivn_bvh`: `IVN_BVH_LIB` → `native/ivn_bvh/<lib>` → `native/ivn_bvh/build/<lib>` (`libivn_bvh.dylib` / `ivn_bvh.dll` / `libivn_bvh.so`).
  - `ivn_selfint`: `IVN_SELFINT_LIB` → `native/ivn_selfint/<lib>` → `native/ivn_selfint/build/<lib>` (`libivn_selfint.dylib` / `ivn_selfint.dll` / `libivn_selfint.so`).
- **Công tắc runtime:** `IVN_USE_NATIVE_CPP=0` (hoặc `false`/`off`, không phân biệt hoa/thường) tắt mọi kernel C++17 native vô điều kiện (rơi về Python/VTK); `IVN_DISABLE_NATIVE_BVH=1` tắt riêng `ivn_bvh` và `IVN_DISABLE_NATIVE_SELFINT=1` tắt riêng đường tăng tốc `ivn_selfint` (`print_model`) (cả hai nhận `1`/`true`/`yes`/`on`).
- **Rosetta / `PythonSlicer` x86_64 trên Apple Silicon:** build `--arch universal` bằng Python native (`arm64`) ra `/tmp` hoặc `native/*/build`, sau đó truyền `IVN_BVH_LIB` / `IVN_SELFINT_LIB` (tránh gọi `clang++` dưới Rosetta gặp lỗi `libxcrun`).
- **Fail closed:** Nếu đặt `IVN_BVH_LIB` hoặc `IVN_SELFINT_LIB` tường minh nhưng trỏ tới file thiếu, hỏng hoặc symlink/reparse-point thì báo lỗi ngay (không rơi âm thầm về Python). Khi không đặt biến môi trường và chưa build binary mặc định thì tự động rơi về Python/VTK sạch sẽ.
