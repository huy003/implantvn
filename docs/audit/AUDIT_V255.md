VERDICT: FAIL

# AUDIT-V255 · Wave 7 · DIBIX Studio

Codex kiểm chéo bản Neon Extra `b157f32` trên `team/AUDIT-V255` ngày 16/12/2026. **P0 = 0 · P1 = 3 · P2 = 2**. Đề nghị giữ V2-55 để sửa và kiểm lại.

## P1 · Chặn nghiệm thu

1. **Bộ lọc batch nhận dấu ngoặc và đuôi bất thường.** [seg_runner.py:171–216](../../ivn/seg_runner.py#L171) và [real_segmentation.py:35–37,149](../../slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py#L149) cùng bỏ sót `(`, `)`. `build_command` nhận 160/160 lượt thử hai ký tự riêng, 80/80 lượt `(())` và 80/80 lượt nháy đơn. Cặp nháy kép bị chặn 80/80. Bộ phân giải nhận 24/24 launcher batch dưới thư mục có ngoặc. Với đối số sạch, bộ phân giải chặn đuôi bất thường nhưng `build_command` nhận `.cMd.`, `.bat ` và `.Bat. ` cả 12/12 lượt vì `rstrip(" .")` chỉ dùng để nhận diện đuôi. Dùng chung quy tắc và kiểm trước khi gọi tiến trình.
2. **Smoke bundle không chạy độc lập, traceback lộ đường dẫn.** [windows_smoke_bundle.py:18–24](../../scripts/windows_smoke_bundle.py#L18) nhập `ImplantVNLib.logic` → `layers.py` → `ivn.geom.dicom_io`. Bỏ `PYTHONPATH` rồi chạy `python scripts/windows_smoke_bundle.py --json --skip-pytest --skip-preflight` từ gốc repo cho `ModuleNotFoundError: No module named 'ivn'`. Đặt lại `PYTHONPATH` và chạy `python -S` cho `ModuleNotFoundError: No module named 'numpy'`. Qua liên kết ở thư mục giả, cả hai cho `rc 1 stdout 0 stderr_has_script_dir True stderr_has_repo True`. Tách import stdlib như [clinic_preflight.py:13–16](../../scripts/clinic_preflight.py#L13), trả lỗi cố định và kiểm CLI trong môi trường sạch.
3. **Bộ test smoke không tương thích Windows và Python 3.9.** [test_v2_55:447–458](../../tests/test_v2_55_studio_shell_and_windows_hardening.py#L447) gọi `mkdir` với tên chứa `|`, `<`, `>`, mỗi ký tự chạy với hai đuôi. Kiểm tĩnh bằng `ntpath.isreserved` cho 6/14 tổ hợp vi phạm [quy tắc Win32](https://learn.microsoft.com/en-us/windows/win32/fileio/naming-a-file#naming-conventions) trước khi test đến bước kiểm bộ lọc. [Bundle:26–30](../../scripts/windows_smoke_bundle.py#L26) chọn chính tệp này. Chạy riêng `fake_lstat` dòng 436 cho `TEST_STUB 3.9.10 AttributeError 'types.SimpleNamespace' object has no attribute 'st_mode'`. Giữ `st_mode` thật cho `COMPLETE_STUB True`. Mô phỏng tên bị cấm và giữ đủ thuộc tính stat.

## P2 · Cần sửa

1. **Shell giữ listener sau `dispose()`.** [main_shell.py:169–176](../../slicer/ImplantVN/ImplantVNLib/ui/main_shell.py#L169) thêm theo `==` và gỡ theo `is`. [studio_chrome.py:663–670,743–747](../../slicer/ImplantVN/ImplantVNLib/ui/studio_chrome.py#L743) lấy lại `self.sync`, tạo bound method khác, và bỏ quên `advanced.toggled`. Test dùng `list.remove` nên che lỗi. Cả Python 3.14 và 3.9 đều cho `chrome retained by view True` sau hai lần `dispose()` và `gc.collect()`. Lưu callback đã nối rồi ngắt cả hai kênh. Qt thật cho thấy số listener tăng từ 1 lên 3 khi gắn lại hai lần.
2. **Thông báo lỗi metadata chứa thư mục.** [real_segmentation.py:348–351](../../slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py#L348) bọc đúng `RealSampleError` nhưng chèn `{d}`. Với SHA-256 khớp, cả UTF-8 sai, JSON cụt và tệp rỗng đều cho `dir_echo True`. Gốc `[]` và `null` cũng thành `RealSampleError`, không lộ thư mục. Nên dùng thông báo cố định. Chỉ quan sát thấy đường dẫn trong ngoại lệ, chưa thấy trong title, topbar hoặc JSON thành công.

## Bằng chứng độc lập

- **Phạm vi trước commit audit.** `git diff 1b2c33a..HEAD` và diff từ `main` đến cây kết hợp cùng cho `9 files changed, 2191 insertions(+), 12 deletions(-)`. `git diff --check` sạch. `git merge-tree --write-tree main HEAD` với `main 689631e` trả `0476de17a98a05216263bbd30909e8c987a0ca45`, mã 0. Kiểm lại khi `main` lên `d714fa6` cũng sạch (`477cc62948b74081d3bd6e7122faec4bbd8052f1`). Sửa `ivn/seg_runner.py`, `scripts/launch_implantvn_chairside.py`, `logic/real_segmentation.py`, `ui/main_shell.py`. Thêm `branding.py`, `ui/studio_chrome.py`, `scripts/windows_smoke_bundle.py`, `tests/test_v2_55_studio_shell_and_windows_hardening.py` và `outputs/agent_mailbox/to_claude/V2-55_DONE.md`. UI/logic tính từ `slicer/ImplantVN/ImplantVNLib/`. Không đổi G1–G3, `config/`, `tests/contracts/` hoặc tên `ivn/`, `slicer/ImplantVN/`, `IMPLANTVN_*`.
- **Batch.** Trên từng runtime, 2 nền mô phỏng (`win32`, `nt`) × 2 backend × 5 đuôi × 4 trường (`executable_path`, `input_path`, `output_dir`, `extra_args`) × 11 ký tự (`& | < > ^ % ! " CR LF NUL`) cho 880/880 `SegmentationError`, `error_echo 0`. Thử riêng `_run_subprocess_backend` với `subprocess.run` thay bằng stub dừng ngay, không thực thi batch.

```text
MOCK_BOUNDARY classic rejected 88 reached_stub 0 error_echo 0
MOCK_BOUNDARY parens rejected 0 reached_stub 16 error_echo 0
MOCK_BOUNDARY pairs rejected 0 reached_stub 8 error_echo 0
MOCK_BOUNDARY suffix rejected 0 reached_stub 8 error_echo 0
```

- **Liên kết.** 3 nguồn (`venv`, `PATH` qua stub `shutil.which`, `IVN_NNUNET_PREDICT`) × 3 cấp cha × 3 nền (`win32`, `nt`, `darwin`). Mỗi runtime từ chối 27/27 symlink tuyệt đối, 27/27 symlink tương đối và 27/27 junction giả `0xA0000003`. Chấp nhận 27/27 đối chứng sạch, `OS_ALIAS private/var True`.
- **Branding và dữ liệu giả.** `BRAND write/delete blocked 20 / 20 tuple True`. `ShellSession` thật với `LOCAL_CLINIC_CBCT`, 7 khóa ca × 5 pathway kể cả trùng khóa demo cho `CLINIC cases 35 echo 0`. Tiêm dấu nhận diện vào báo cáo preflight, đường dẫn và stderr giả, cả hai chế độ xuất đều `sentinel False path False`. CLI từ chối khóa ca lạ với mã 2, không lặp đầu vào.
- **Chạy kiểm tra.** `resource_guard.py --kind python --wait` cho pytest và PythonSlicer, `--kind slicer --wait` cho GUI, lồng cả hai cho bundle có preflight và pytest. Dùng UTF-8 và các biến giới hạn luồng bằng 1. `.venv` 3.14.6 và PythonSlicer 3.9.10 cùng nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V255/ivn/__init__.py`. Sáu tệp chỉ định (`v2_55`, `v2_26` gồm `ChairsideWindow.__new__`, `v2_51`, `seg_runner`, `v2_ux_chairside`, `v2_43`) chạy `pytest -q -n 1`.

```text
183 passed in 1.90s
AST_39_OK 8
PythonSlicer real_lower bundle+masks+chrome OK
PythonSlicer real_upper bundle+masks+chrome OK
OK: 0 portability violations found.
Windows readiness: 259 files, 0 findings (advisory)
OK: WP V2-55 passed anti-shortcut & anti-overfit gate.
Chairside startup OK real_lower demo
Chairside scene closed OK
Chairside startup OK real_upper demo
Chairside scene closed OK
```

### Qt/MRML thật · Slicer 5.8.1

`--headless-smoke --case` từng hàm trả mã 0. Probe `ChairsideWindow` dùng `--exit-after-startup`, `IMPLANTVN_NO_AUTOLOAD=1`. Tiêu đề ban đầu `DIBIX Studio — Implant`. Đã bấm nút, kiểm layout manager, đồng bộ hai chiều và 4 trạng thái phòng khám giả trên title và topbar. Banner ẩn khi mở hàm dưới, hiện lại lúc đóng scene. `scripts/slicer_chairside_check.py:run(..., "four")` tính cả nút nạp ca, đếm riêng lần kéo mô phỏng và kiểm gói nháp trong thư mục tạm. Số listener giữ ở 1 qua đổi ca.

```text
AUDIT_QT layout OneUp3D 4
AUDIT_QT layout Conventional 2
AUDIT_QT layout FourUp 3
AUDIT_QT mode 4-9-4 both directions OK
AUDIT_QT clinic sentinels 4/4 OK
[V2-UX] real_lower four PASS overlay=59.23s preview=106.75s drag=1 clicks=6 changes=[2, 3, 4] elapsed=150.02s
[V2-UX] real_upper four PASS overlay=35.23s preview=70.30s drag=1 clicks=6 changes=[2, 3, 4] elapsed=110.35s
AUDIT_QT dispose 1 1 retained True
AUDIT_QT post-clear 1
AUDIT_QT after remount 1 2
AUDIT_QT after remount 2 3
AUDIT_QT after cleanup 3
```

### Smoke bundle trên Mac

Với `.venv` và `PYTHONPATH="$PWD"`, `scripts/windows_smoke_bundle.py` mặc định và `--json` cùng trả mã 0, không thấy đường dẫn hay tên riêng trong đầu ra thành công. JSON ghi `"overall_ok": true`, `"offline_ready": true`, `"dental_segmentator": false`, `"local_predictor": true`, cả hai bundle `"ready"`. Smoke GUI mặc định `SKIP`, đã chạy riêng bên trên.

```text
  [PASS] clinic_preflight     Slicer=5.8.1 | runtime=True | device=cpu | NVIDIA=unknown | predictor=True | offline=True
  [PASS] windows_pytest_smoke targets=3 | passed=128 | failed=0 | skipped=0
OVERALL: PASS
```

## Đối chiếu và giới hạn

- BSR tại `~/Desktop/blue` gồm `x/kb/K8_segmentation_dossier.md`, `x/tech/functions.sqlite` (BlueSkyPlan.exe `0x140643040`, `0x1406967a0`, `0x1407569e0`), `x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml` và `01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml`. Luồng đổi workspace và ẩn toolbar phù hợp với cách gọi layout trực tiếp trong `~/Desktop/implant/opensource/Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py:681`. `SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/Signal.py:23–41` quản lý callback bằng ID. `dentistry-implant-planner/tests/test_phantom.py:681–700` kiểm import trong tiến trình sạch.
- [CVE-2024-24576](https://blog.rust-lang.org/2024/04/09/cve-2024-24576/) được công bố cho thư viện chuẩn Rust. Đối với Python, [tài liệu subprocess](https://docs.python.org/3/library/subprocess.html#security-considerations) cảnh báo Windows có thể xử lý batch qua shell. Số đo ở đây chỉ chứng minh hành vi bộ lọc. Chưa chạy Windows/NTFS thật, GPU nnU-Net hoặc toàn bộ pytest. Kiểm kỹ thuật trên macOS ARM64 bằng dữ liệu giả và hai ca mẫu nội bộ, chưa nghiệm thu lâm sàng.
