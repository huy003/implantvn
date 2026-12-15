VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V226: kiểm chéo độc lập `team/V2-26` (`9bdf484`, gốc `33f47b3`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226` (nhánh `team/AUDIT-V226` từ `team/V2-26` `9bdf48456198275bfda9d2a9d3ca7d0a4e4af15f`, gốc `main` `33f47b3fc2487a091d4855db65dcd97ab7a2c3f3`). Không chỉnh sửa mã sản phẩm; chỉ kiểm tra toàn bộ diff/mã nguồn, chạy kiểm thử, thực hiện probe độc lập (phản ví dụ, `clinic_preflight.py`, `Launch_ImplantVN.command`, `Slicer 5.8.1` headless smoke và cửa sổ Qt tương tác đóng/mở), và ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python, `PythonSlicer` tại `/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer`, `Slicer 5.8.1` Qt/MRML tại `/Users/dinhphuhuy/Applications/Slicer.app/Contents/MacOS/Slicer`); **chưa chạy `scripts/Launch_ImplantVN.bat` và chưa chạy Slicer trên máy trạm Windows thật** (Windows được kiểm tra bằng unit test/probe giả lập cấu trúc thư mục và kiểm tra tĩnh AST/batch); chưa kiểm định lâm sàng.

## 1. Xác nhận môi trường, phạm vi diff và đường dẫn `ivn`

- **Worktree ban đầu sạch:** `git status --short` rỗng tại `9bdf48456198275bfda9d2a9d3ca7d0a4e4af15f`.
- **Đường dẫn `import ivn`:** `PythonSlicer` nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/ivn/__init__.py`.
- **Phạm vi `git diff main...HEAD` (9 tệp, `+765 / -1` dòng):**
  - [launcher.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/slicer/ImplantVN/ImplantVNLib/logic/launcher.py) (`+134`)
  - [launch_implantvn_chairside.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/scripts/launch_implantvn_chairside.py) (`+139`)
  - [clinic_preflight.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/scripts/clinic_preflight.py) (`+174`)
  - [Launch_ImplantVN.command](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/scripts/Launch_ImplantVN.command) (`+20`, mode `100755`)
  - [Launch_ImplantVN.bat](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/scripts/Launch_ImplantVN.bat) (`+44`, mode `100644`)
  - [check_wp_gate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/scripts/check_wp_gate.py) (`+3 / -1`)
  - [USER_GUIDE_CHAIRSIDE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/docs/USER_GUIDE_CHAIRSIDE.md) (`+25`)
  - [test_v2_26_launcher.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/tests/test_v2_26_launcher.py) (`+209`)
  - [V2-26_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/outputs/agent_mailbox/to_claude/V2-26_DONE.md) (`+17`)

## 2. Xác minh checklist kiểm định

1. **Không nhân bản logic CAD / decision / registration & chuẩn hóa UTF-8:**
   - [launcher.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/slicer/ImplantVN/ImplantVNLib/logic/launcher.py) chỉ xử lý tìm kiếm Slicer, cô lập biến môi trường (`PYTHONHOME`, `PYTHONPATH`, `VIRTUAL_ENV` bị xóa; bật `PYTHONUTF8=1`, `IMPLANTVN_NO_AUTOLOAD=1`, và `LANG=en_US.UTF-8`, `LC_ALL=en_US.UTF-8` ngoài Windows), kiểm tra `manifest.json` cấp đầu thư mục mẫu và dựng lệnh `--no-splash --no-main-window`.
   - [launch_implantvn_chairside.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/scripts/launch_implantvn_chairside.py) dựng `ChairsideWindow` (`QSplitter` + `qSlicerLayoutManager` layout 4 khung `SlicerLayoutFourUpView`) bọc trực tiếp `slicer.util.getModuleWidget("ImplantVN")` (`self.shell = self.widget.shell_view`), ủy quyền toàn bộ vòng đời ca/chế độ/đóng cảnh cho `ImplantVNWidget` và `ImplantVNShellView`.
   - [clinic_preflight.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/scripts/clinic_preflight.py) tái sử dụng `run_env_check`, `BUNDLE_FORMAT`, `_sha256`, `SEG_FILES`, `SEG_DATASET`, `_segmentator_paths`; `_safe_fields()` lọc trắng toàn bộ đầu ra, loại bỏ đường dẫn cục bộ, log ngoại lệ, tên GPU và metadata ca.
   - Tìm Slicer đa nền tảng: ưu tiên `IMPLANTVN_SLICER_EXE`, sau đó `SLICER_EXE` (loại khoảng trắng/dấu ngoặc kép, hỗ trợ `expanduser()`), trên `darwin` kiểm tra `/Applications/Slicer.app` rồi `~/Applications/Slicer.app`, trên `win32` quét `LOCALAPPDATA\slicer.org\Slicer 5.*` và `ProgramFiles\Slicer 5.*` với sắp xếp số tuple (`5.10.1 > 5.9.9`, loại bỏ `5.preview` hoặc `4.x`), hỗ trợ đường dẫn có khoảng trắng/Unicode.
2. **Kiểm tra diff `scripts/check_wp_gate.py` & `check_windows_readiness.py`:**
   - Diff trên [check_wp_gate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/scripts/check_wp_gate.py#L93-L94) chỉ thêm `import os` và `env={**os.environ, "PYTHONUTF8": "1"}` cho 3 lệnh `git` trong `_git_changed_files()`; không nới lỏng bất kỳ điều kiện cổng nào.
   - `scripts/check_windows_readiness.py` trả về `Windows readiness: 230 files, 0 findings (advisory)`.
3. **Kiểm tra `Launch_ImplantVN.command` & `Launch_ImplantVN.bat`:**
   - `scripts/Launch_ImplantVN.command` có bit thực thi `100755`, trích dẫn đúng `"$exe"`, `"$IMPLANTVN_ROOT/..."`, `"$@"`, dọn `PYTHONHOME`/`PYTHONPATH`/`VIRTUAL_ENV`, bật `PYTHONUTF8=1 LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8`, và chuyển hướng output để không lộ đường dẫn khi thất bại.
   - `scripts/Launch_ImplantVN.bat` dùng `setlocal EnableExtensions DisableDelayedExpansion`, tính `IMPLANTVN_ROOT`, bật `PYTHONUTF8=1`, so sánh số `MINOR`/`PATCH` cho thư mục `Slicer 5.*`, trích dẫn đường dẫn có khoảng trắng và dừng chờ phím (`pause`) kèm thông báo chung khi thiếu Slicer hoặc khởi chạy lỗi.

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (ghi chú nhỏ, không chặn merge)**
  1. **P2-1 ([Launch_ImplantVN.bat](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/scripts/Launch_ImplantVN.bat#L10-L11)):** `Launch_ImplantVN.bat` chưa chạy thực nghiệm trên phần cứng Windows thật; về mặt tĩnh, `if exist "%IMPLANTVN_SLICER_EXE%"` không tự gỡ dấu ngoặc kép bao quanh giá trị biến (khác với `launcher.find_slicer()` dùng `.strip('"')`), nên nếu người dùng gán biến môi trường kèm ngoặc kép trong `cmd.exe`, nhánh override có thể bị bỏ qua và rơi về tìm kiếm tự động.
  2. **P2-2 ([Launch_ImplantVN.command](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/scripts/Launch_ImplantVN.command#L10-L12)):** `Launch_ImplantVN.command` chạy `Slicer` trực tiếp với `env` hiện hành (không gỡ `IMPLANTVN_DEMO_BUNDLE_DIR` nếu người dùng đặt sẵn đường dẫn không hợp lệ mà không truyền `--case`/`--bundle-dir`), tuy nhiên `launch_implantvn_chairside.py` đã kiểm tra `bundle_root()` và chỉ gắn lại biến khi hợp lệ nên cửa sổ trống vẫn mở an toàn.

## 4. Kết quả kiểm chứng và probe độc lập

### 4.1. Pytest, Portability, Windows Readiness & WP Gate (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-n 1`)

- `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 tests/test_v2_26_launcher.py slicer/ImplantVN/tests/test_slicer_smoke_offline.py`
  → **20 passed in 2.84s** (exit `0`).
- `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py`
  → `OK: 0 portability violations found.` (exit `0`).
- `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py slicer/ImplantVN/ImplantVNLib/logic/launcher.py scripts/launch_implantvn_chairside.py scripts/clinic_preflight.py scripts/check_wp_gate.py tests/test_v2_26_launcher.py`
  → `OK: 0 portability violations found.` (exit `0`).
- `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py`
  → `Windows readiness: 230 files, 0 findings (advisory)` (exit `0`).
- `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --wp V2-26 --base main`
  → `OK: WP V2-26 passed anti-shortcut & anti-overfit gate.` (exit `0`).

### 4.2. Probe `clinic_preflight.py` và `PythonSlicer`

- **`PythonSlicer` import `ivn`:** `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONPATH="$PWD" /Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer -c 'import ivn; print(ivn.__file__)'`
  → `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V226/ivn/__init__.py` (exit `0`).
- **`clinic_preflight.py --json` khi không có thư mục mẫu (`env -u IMPLANTVN_DEMO_BUNDLE_DIR`):** exit `0`
  → `ok=true`, `platform="macOS"`, `slicer_found=true`, `slicer_version="5.8.1"`, `utf8_ok=true`, `runtime_ok=true`, `local_predictor=true`, `dental_segmentator=false`, `device="cpu"`, `bundle_dir_found=false`, `bundles={"real_lower":"missing","real_upper":"missing"}`, `offline_ready=false`; không rò rỉ đường dẫn cục bộ hay PHI.
- **`clinic_preflight.py --json` và dạng văn bản với `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`:** exit `0`
  → `ok=true`, `bundle_dir_found=true`, `bundles={"real_lower":"ready","real_upper":"ready"}`, `offline_ready=true`, `disk_free_gib=52.8`; không rò rỉ đường dẫn cục bộ hay PHI.

### 4.3. Probe `Launch_ImplantVN.command`, `Slicer 5.8.1` headless smoke & Qt tương tác

1. **`./scripts/Launch_ImplantVN.command --mode audit --case real_lower --bundle-dir /Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles --headless-smoke`:** exit `0` (48.4s).
2. **`./scripts/Launch_ImplantVN.command --mode audit --case real_upper --bundle-dir /Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles --headless-smoke`:** exit `0` (29.6s).
3. **`Slicer 5.8.1 --no-splash --no-main-window --additional-module-paths "$PWD/slicer/ImplantVN" --python-script "$PWD/scripts/launch_implantvn_chairside.py" -- --headless-smoke --case real_lower`:** exit `0` (1m15s) → `Chairside startup OK real_lower demo`, `Chairside scene closed OK`.
4. **`Slicer 5.8.1 ... -- --headless-smoke --case real_upper`:** exit `0` (57.9s) → `Chairside startup OK real_upper demo`, `Chairside scene closed OK`.
5. **Probe Qt/MRML tương tác mở & đóng độc lập (`probe_v226_qt.py` trong Slicer 5.8.1):** exit `0` (1m26s) — chạy `chairside.main(slicer, [])` (chế độ tương tác không nạp ca sẵn), xác nhận tiêu đề `"ImplantVN Chairside"`, 4 trang, `workflow_mode == "demo"`, `demo_bundle is None`, đủ `threeDWidget(0)` và 3 khung lát cắt `Red`/`Yellow`/`Green`, có observer `StartCloseEvent`/`EndCloseEvent`; sau đó gọi `shell.open_case("real_lower")` xác nhận nạp CBCT hợp lệ và đóng cửa sổ bằng `window.close()` kích hoạt `lastWindowClosed()` → `Chairside scene closed OK`, cảnh MRML được dọn sạch và các observer được gỡ hoàn toàn (`[PROBE-QT] Interactive open/close + MRML observers cleanup PASS`), không treo hay crash.
6. **Probe phản ví dụ độc lập (`probe_v226_counterexamples.py`):** exit `0` (`[COUNTEREXAMPLE] ALL PYTHON PROBES PASS`) — kiểm chứng sắp xếp phiên bản Windows (`5.10.1 > 5.10.0 > 5.9.9 > 5.8.1`, bỏ qua `5.10.2-rc1` và `4.13.0`), đường dẫn Unicode/khoảng trắng có ngoặc kép (`Phòng khám Nha khoa`, `Bệnh án mẫu`), `Launch_ImplantVN.command` thoát `1` kèm thông báo Slicer 5.8+ khi thiếu Slicer, và thoát `1` không rò rỉ đường dẫn khi truyền `--bundle-dir` không hợp lệ.
