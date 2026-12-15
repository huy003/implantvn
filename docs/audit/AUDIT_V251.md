VERDICT: PASS — P0: 0 · P1: 0 · P2: 4 (không chặn merge)

# AUDIT-V251: kiểm chéo độc lập khác hãng `team/V2-51` (`94a73c2`, gốc `74129d4`)

Ngày 15/12/2026. Thanh tra viên độc lập khác hãng (**Gemini 4 Neon Extra** kiểm chéo **OpenAI `codex4`**) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251` (nhánh `team/AUDIT-V251` từ `team/V2-51` `94a73c2efaffd439c18a2a996f4d3c4595d46af4`, gốc `74129d47ceb3b11bd77d985e4eeda0695dc98d32`, merge-base với `main` tại `74129d47ceb3b11bd77d985e4eeda0695dc98d32`). Không chỉnh sửa mã sản phẩm hoặc test; chỉ đọc toàn bộ diff, đối chiếu nguồn BSR/OSS, kiểm tra cú pháp Python 3.9, chạy probe phản ví dụ độc lập trên cả `.venv` (Python 3.14.6) và `PythonSlicer` (Python 3.9.10), chạy kiểm thử hồi quy liên quan, static gates, `PythonSlicer` trên `real_lower` + `real_upper`, và `clinic_preflight.py` (gọi `Slicer 5.8.1`), rồi ghi và commit duy nhất tệp báo cáo này trên `team/AUDIT-V251`.

## Ranh giới kiểm chứng (đã kiểm vs chưa kiểm)

- **Đã kiểm:** kỹ thuật trên macOS ARM64 (`.venv` Python 3.14.6, `PythonSlicer` 3.9.10, `Slicer 5.8.1` qua `scripts/clinic_preflight.py`), kiểm thử hồi quy 12 tệp liên quan (`326 passed`), probe phản ví dụ độc lập ngoài pytest mô phỏng Windows (`win32`/`nt`, `ntpath`, `PureWindowsPath`, `subprocess.list2cmdline`) và POSIX (`darwin`/`linux`), kiểm tra đọc nguồn thực tế tại `/Users/dinhphuhuy/Desktop/blue` và `/Users/dinhphuhuy/Desktop/implant/opensource`, xác minh `get_real_bundle -> load_segmentation` trên 2 bundle thật tại chỗ (`real_lower`, `real_upper`), và 3 cổng tĩnh (`check_portability.py`, `check_windows_readiness.py`, `check_wp_gate.py`).
- **Chưa kiểm:** chưa chạy thực nghiệm trên máy trạm Windows thật (đặc biệt hành vi thực thi thật của `CreateProcessW`/`cmd.exe` với `.cmd`/`.bat` và NTFS junction trên Windows), chưa chạy full repo `tests/` (tuân thủ giới hạn tài nguyên M1 16GB), chưa chạy lại suy luận GPU nnU-Net, và chưa nghiệm thu lâm sàng.

## 1. Phạm vi diff, cú pháp Python 3.9 và tương thích `main`

- **Đường dẫn nạp `ivn`:** cả `.venv` (`3.14.6`), `PythonSlicer` (`3.9.10`) và `Slicer 5.8.1` (`clinic_preflight.py` với `runtime_ok=true`) đều nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/ivn/__init__.py`.
- **Cú pháp Python 3.9 (`ast.parse(..., feature_version=(3, 9))`):** PASS trên cả 2 tệp Python sửa/thêm.
- **Phạm vi `git diff --numstat 74129d4..HEAD` (đúng 3 tệp, `+240 / -6` dòng; 0 chạm `G1–G3`, `ivn/`, `config/`, `tests/contracts/`):**
  - `A` [V2-51_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/outputs/agent_mailbox/to_claude/V2-51_DONE.md) (`+13 / -0`)
  - `M` [real_segmentation.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py) (`+55 / -6`)
  - `A` [test_v2_51_windows_segmentation_exe.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/tests/test_v2_51_windows_segmentation_exe.py) (`+172 / -0`)
- **Tương thích `main` hiện tại (`3e55b013bddc012351fad64e36a8315336a381ba`):** `git merge-tree --write-tree main HEAD` tạo tree `74e091ad25aab1b7a1d289ba0bc7cf466c7a0fbc` sạch 0 xung đột; `git diff --name-only main 74e091ad...` khớp chính xác 3 tệp nêu trên.

## 2. Xác minh đối kháng & đối chiếu nguồn BSR / OSS

### 2.1. Probe phản ví dụ độc lập ngoài pytest (`.venv` 3.14.6 & `PythonSlicer` 3.9.10)

1. **Thứ tự ưu tiên Windows (`win32`/`nt`) vs POSIX (`darwin`/`linux`) ([real_segmentation.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py#L84-L135)):**
   - Windows tuân đúng thứ tự: `IVN_NNUNET_PREDICT` → `venv/Scripts/nnUNetv2_predict.exe` → `.cmd` → `.bat` → `venv/bin/nnUNetv2_predict.exe` → `shutil.which("nnUNetv2_predict")`.
   - Tệp thường không có đuôi `venv/Scripts/nnUNetv2_predict` và `venv/bin/nnUNetv2_predict` (kể cả mode `0o755`) bị bỏ qua hoàn toàn trên Windows, kể cả khi `shutil.which` trả về nó.
   - Tên tệp hoa/thường trên Windows (`NNUNETV2_PREDICT.EXE`, `NnUNetv2_Predict.CmD`) được chấp nhận qua `.stem.lower()` / `.suffix.lower()`; POSIX giữ so khớp phân biệt chữ hoa/thường nghiêm ngặt (`path.name == "nnUNetv2_predict"` + `os.access(path, os.X_OK)`).
   - Đường dẫn có khoảng trắng và Unicode tiếng Việt (`Phòng khám Nha khoa Hà Nội`, `Phòng khám Sài Gòn`) chạy sạch qua `_segmentator_paths` và `clinic_case_import._run_segmentator`.
   - Kiểm tra `PureWindowsPath`: `C:\...\nnUNetv2_predict.exe` và UNC `\\fileserver\clinic\nnUNetv2_predict.exe` có `is_absolute() == True`; đường dẫn tương đối theo ổ đĩa (`C:nnUNetv2_predict.exe`), thiếu ổ đĩa (`\venv\Scripts\nnUNetv2_predict.exe`), và tương đối từ `shutil.which` (`.\nnUNetv2_predict.exe`) có `is_absolute() == False` và bị từ chối.
2. **Đầu vào đối kháng cho `IVN_NNUNET_PREDICT`, NUL, tên giả mạo & symlink:**
   - Mọi giá trị sai (`""`, `"   "`, đường dẫn tương đối `nnUNetv2_predict.exe`, `./...`, `../...`, tên giả `evil.exe`, `nnUNetv2_predict.py`, `nnUNetv2_predict.exe.bat`, `nnUNetv2_predict.cmd.exe`, `.ps1`, `.com`, `.`, không đuôi, thư mục trùng tên `nnUNetv2_predict.exe/`, NUL `\x00` ở đầu/giữa/cuối) đều fail closed bằng `SegmentationUnavailable` có nhãn `IVN_NNUNET_PREDICT` và **không** rơi về launcher nội bộ.
   - `seg_home` chứa `\x00` (đầu/giữa/cuối) bị chặn trước khi gọi `shutil.which`. Thiếu `nnUNet_results/Dataset112_DentalSegmentator_v100` vẫn fail closed ngay cả khi `IVN_NNUNET_PREDICT` hợp lệ.
   - **Symlink lá** bị từ chối ở cả `venv`, `PATH` và `IVN_NNUNET_PREDICT`; **symlink thư mục cha** bị bỏ lọt (ghi nhận tại **P2-2**).
3. **Cách gọi `subprocess` trên Windows cho `.cmd`/`.bat` vs `.exe`, `PYTHONPATH` & `PYTHONUTF8=1`:**
   - `clinic_case_import._run_segmentator` ghép `PYTHONPATH` đúng bằng `os.pathsep` (`;` trên Windows, `:` trên POSIX), giữ nguyên đường dẫn Unicode và luôn đặt `PYTHONUTF8=1`. `ivn/seg_runner.py` cũng đặt `PYTHONUTF8=1` cho tiến trình con `nnUNetv2_predict`.
   - Đường chạy `.cmd`/`.bat` đi qua `ivn/seg_runner.py:_run_subprocess_backend()` (`subprocess.run(cmd, shell=False)`): phân tích chi tiết rủi ro `CreateProcessW` ngầm gọi `cmd.exe /c` (CVE-2024-24576 / BatBadBut) với `&`/`^`/`%`/khoảng trắng được ghi nhận tại **P2-1**.
4. **`AUDIT-V245 P2-2` (`_model_version`, NUL, JSON sai kiểu, SHA-256 & `draft_ai`, [real_segmentation.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py#L241-L323)):**
   - `_model_version()` chặn `\x00` ở đầu/giữa/cuối/đơn lẻ (`"\x00v1"`, `"v1\x00x"`, `"v1\x00"`, `"\x00"`), chuỗi rỗng/khoảng trắng và mọi kiểu không phải `str` trên cả cache mới (`load_segmentation`) lẫn cache cũ (`_legacy_cache` trực tiếp và qua `load_segmentation`).
   - Gốc JSON của `seg_meta.json` là `[]`, `123`, `"v1"`, `null`, `true`, `false` (kèm SHA-256 hợp lệ) đều ném `RealSampleError` trước `meta.get("review_status")`, không còn `AttributeError`.
   - Bảo toàn đầy đủ kiểm SHA-256 (`seg.npz`, `seg_meta.json`, `meta.json`, `arrays.npz`) và bắt buộc `review_status == "draft_ai"`.
   - Ghi nhận biên JSON hỏng cú pháp/sai UTF-8 khi SHA-256 bị khớp giả lập tại **P2-3**.

### 2.2. Đối chiếu nguồn BSR & OSS (đã xác minh tồn tại trên đĩa)

- **BSR (`/Users/dinhphuhuy/Desktop/blue`):** đã đọc và xác minh [K8_segmentation_dossier.md](file:///Users/dinhphuhuy/Desktop/blue/x/kb/K8_segmentation_dossier.md), truy vấn read-only `x/tech/functions.sqlite` xác nhận tồn tại đủ 3 địa chỉ `BlueSkyPlan.exe_7427C8405226` (`140835920`, `1410f0ce0`, `1410eb130`), xác minh `x/tools/output/inventory/all_files.csv` có mục `BlueSkyPlan\BlueSkyPlan4\CNNRuntime\models\models.xml` và đọc [BlueSkyPlan4_CNNRuntime_models_models.xml](file:///Users/dinhphuhuy/Desktop/blue/x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_CNNRuntime_models_models.xml). Kết luận BSR nạp TorchScript nội bộ (`.pt.enc`) còn ImplantVN giữ CLI nnU-Net là xác thực.
- **OSS (`/Users/dinhphuhuy/Desktop/implant/opensource`):** đã đọc đúng các đoạn trích dẫn: [SegmentationWidget.py](file:///Users/dinhphuhuy/Desktop/implant/opensource/SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py#L255-L308), [Method.py](file:///Users/dinhphuhuy/Desktop/implant/opensource/SlicerAutomatedDentalTools/AREG/AREG_Method/Method.py#L31-L73), [segmentation.py](file:///Users/dinhphuhuy/Desktop/implant/opensource/SlicerAutomatedDentalTools/ALI_IOS/ALI_IOS_utils/segmentation.py#L58-L69), và [AMASSS_CLI.py](file:///Users/dinhphuhuy/Desktop/implant/opensource/SlicerAutomatedDentalTools/AMASSS_CLI/AMASSS_CLI.py#L51-L79).

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 4 (ghi nhận kỹ thuật phòng thủ và biên nền tảng Windows, không chặn merge V2-51)**
  1. **P2-1 — Rủi ro thực thi `.cmd`/`.bat` trên Windows qua `subprocess.run(..., shell=False)` (CVE-2024-24576 / BatBadBut, [real_segmentation.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py#L31) & [seg_runner.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/ivn/seg_runner.py#L1121-L1131)):**
     `real_segmentation.py` chấp nhận launcher `.cmd`/`.bat` và truyền `executable_path=paths["exe"]` xuống `ivn.seg_runner._run_subprocess_backend()` gọi `subprocess.run(cmd, shell=False)`. Trên Windows, khác với tệp PE `.exe` chạy trực tiếp, `CreateProcessW(None, list2cmdline(cmd))` **ngầm gọi `cmd.exe /c`** khi `cmd[0]` là `.bat`/`.cmd` (dù đã truyền `shell=False` — hành vi được tài liệu chính thức của Python `subprocess` cảnh báo sau BatBadBut). Đọc `subprocess.py:572` (`PythonSlicer` 3.9.10) và chạy probe `[2]`/`[2b]` cho thấy `list2cmdline` chỉ bọc ngoặc kép khi chuỗi có khoảng trắng/tab/rỗng, **không** bọc hay thoát ký tự điều khiển của `cmd.exe` (`&`, `|`, `<`, `>`, `^`, `%`, `!`):
     - Với `C:\Clinic&Lab\venv\Scripts\nnUNetv2_predict.cmd` và `%TEMP%` = `C:\Users\DrA&B^1%TEMP%\Temp\ivn_seg_1\input`, `list2cmdline` giữ nguyên không ngoặc (`exe_quoted=False, in_quoted=False, has_unquoted_amp=True`), dễ gây gãy lệnh hoặc command injection qua `cmd.exe`.
     - Ngay cả khi có khoảng trắng (được bọc ngoặc), `%VAR%` vẫn bị `cmd.exe` bung bên trong ngoặc kép; nếu đối số cuối cũng bọc ngoặc (`disable_tta=False` + checkpoint/arg có khoảng trắng: `starts_quote=True, ends_quote=True`) sẽ chạm lỗi tước ngoặc ngoài của `cmd.exe /c`; ngoài ra `cmd.exe` phân tích đường dẫn batch theo OEM codepage thay vì `PYTHONUTF8=1`, có thể lỗi với đường dẫn tiếng Việt Unicode trên Windows không bật Beta UTF-8 (`chcp 65001`), và sẽ thất bại (lỗi `WinError 193`/khởi chạy) nếu chính sách máy trạm chặn `cmd.exe` hoặc `ComSpec` hỏng.
     - *Lý do xếp P2 (không chặn merge V2-51):* cài đặt chuẩn `pip install nnunetv2` trên Windows sinh PE gốc `venv\Scripts\nnUNetv2_predict.exe` được V2-51 ưu tiên số 1 (miễn nhiễm hoàn toàn với `cmd.exe`); đồng thời V2-51 bị cấm sửa `ivn/seg_runner.py` (nơi sinh `%TEMP%` `in_dir`/`out_dir` và gọi `subprocess.run`). Khuyến nghị mở WP kế tiếp chặn metacharacter `cmd.exe` cho nhánh `.cmd`/`.bat` ở cả `real_segmentation.py` và `ivn/seg_runner.py` (hoặc giới hạn về `.exe`) trước khi triển khai `.cmd`/`.bat` trên máy trạm Windows.
  2. **P2-2 — Kiểm tra symlink trong `_usable_predictor()` chỉ kiểm nút lá, bỏ lọt symlink thư mục cha và NTFS junction ([real_segmentation.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py#L84-L106)):**
     Thông báo lỗi khẳng định `"không dùng liên kết tượng trưng"`, nhưng `path.is_symlink()` chỉ chạy `lstat` trên thành phần cuối cùng. Probe `[1f]` chứng minh symlink lá bị từ chối đúng (`leaf_venv_rejected=True`, `leaf_override_rejected=True`), nhưng symlink ở thư mục cha (`linked_parent_dir -> attacker_real_dir`, `venv/Scripts -> attacker_real_dir`, `venv/bin -> attacker_real_dir`) đều bị bỏ lọt (`PARENT_override_ACCEPTED=True`, `PARENT_venv_win_ACCEPTED=True`, `PARENT_venv_posix_ACCEPTED=True`). Ngoài ra, trên Windows dưới `PythonSlicer` 3.9.10, `Path.is_symlink()` không phát hiện NTFS directory junction (`mklink /J`). Lưu ý khi sửa cần tránh từ chối nhầm symlink hệ thống `/var -> private/var`, `/tmp -> private/tmp` trên macOS (nên kiểm các nút con tương đối dưới `seg_home` như `venv`, `venv/Scripts`, `venv/bin`).
  3. **P2-3 — `seg_meta.json` hỏng cú pháp JSON hoặc sai UTF-8 (khi khớp SHA-256 giả lập) ném `JSONDecodeError`/`UnicodeDecodeError` thay vì `RealSampleError` ([real_segmentation.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py#L287)):**
     V2-51 đã xử lý sạch mọi gốc JSON hợp lệ sai kiểu (`[]`, `123`, `"v1"`, `null`, `true`, `false` → `RealSampleError`, không `AttributeError`) và mọi NUL trong `model_version`. Tuy nhiên dòng 287 `json.loads(payload["seg_meta.json"])` chưa bọc `try/except (ValueError, UnicodeDecodeError)` (khác với `real_sample.py:310-314`). Probe `[4c]` xác nhận cặp `seg_meta.json` + `manifest.json` tự tạo khớp SHA-256 với `b"{not valid json"`, `b""`, `b"\xff\xfe\x00"` lần lượt ném `JSONDecodeError`, `JSONDecodeError`, `UnicodeDecodeError` thay vì `RealSampleError`. Vẫn fail-closed hoàn toàn, và hỏng đĩa tự nhiên bị chặn trước bởi kiểm SHA-256 ở dòng 285 (`RealSampleError`).
  4. **P2-4 — Biên nền tảng Windows (`shutil.which` trên Python 3.9, đường dẫn UNC, test cũ & chưa chạy Windows thật):**
     - Đã kiểm `PythonSlicer` 3.9.10 `shutil.py:1428-1434`: trên Windows, Python 3.9 tự chèn `os.curdir` (`.`) vào đầu `PATH`; điều kiện `exe.is_absolute()` của V2-51 đã **chặn an toàn** việc chạy tệp tương đối từ CWD (`[1e]`), nhưng nếu CWD hoặc mục `PATH` đứng trước chứa tệp bị loại (tương đối/symlink/`.com`), `shutil.which` dừng ở kết quả đầu và không quét tiếp các mục hợp lệ phía sau (fail-closed); đồng thời `PATHEXT` mặc định của Windows đặt `.BAT` trước `.CMD`.
     - Đường dẫn UNC (`\\server\share\nnUNetv2_predict.exe`) có `is_absolute() == True`, nên được chấp nhận nếu truy cập được (ghi chú nếu chính sách phòng khám chỉ muốn chạy tệp cục bộ).
     - Test có sẵn [test_real_sample.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/slicer/ImplantVN/tests/test_real_sample.py#L276-L278) (`test_segmentation_unavailable_is_fail_closed`) không cô lập `PATH`/`IVN_NNUNET_PREDICT`, nên sẽ chuyển thông báo sang `"Chưa có weights"` nếu chạy pytest bên trong môi trường đã cài sẵn `nnUNetv2_predict` trên `PATH` (đạt sạch trong `.venv` chuẩn).
     - Chưa kiểm chứng thực nghiệm trên máy trạm Windows thật.

## 4. Lệnh kiểm chứng và kết quả nguyên văn

Mọi lệnh Python/`pytest`/`PythonSlicer` chạy trong `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251` đều bọc qua `resource_guard.py --kind python --wait -- env PYTHONPATH="$PWD" LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`.

### 4.1. Git scope, Mergeability & Python 3.9 AST

```text
main    = 3e55b013bddc012351fad64e36a8315336a381ba
HEAD    = 94a73c2efaffd439c18a2a996f4d3c4595d46af4
base    = 74129d47ceb3b11bd77d985e4eeda0695dc98d32 (merge-base main HEAD)
git merge-tree --write-tree main HEAD -> 74e091ad25aab1b7a1d289ba0bc7cf466c7a0fbc (0 conflicts)

venv python = 3.14.6 ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/ivn/__init__.py
AST 3.9 OK: slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py
AST 3.9 OK: tests/test_v2_51_windows_segmentation_exe.py
```

### 4.2. Probe phản ví dụ độc lập (`.venv` 3.14.6 & `PythonSlicer` 3.9.10, exit `0` cả hai)

```text
PYTHON=3.9.10 ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/ivn/__init__.py
[1a] Windows venv precedence (.exe -> .cmd -> .bat -> bin/.exe) + ignore extensionless: PASS
[1b] Extensionless nnUNetv2_predict in Scripts/bin/PATH rejected on Windows: PASS
[1c] Case-insensitive Windows (.EXE/.CmD) & strict case POSIX: PASS
[1d] Fake names (evil.exe/.py/.exe.bat/.cmd.exe/.ps1/.com/./extless), dir collision, relative override: PASS
[1e] Windows drive/UNC/drive-relative/root-relative & relative shutil.which (curdir): PASS (UNC is_absolute=True noted)
[1f] Symlinks: leaf_venv_rejected=True, leaf_override_rejected=True, PARENT_override_ACCEPTED=True (/var/folders/gl/cvf63k350k1cl4fg7gv20_vw0000gn/T/audit_v251_um2s57uj/linked_parent_dir/nnUNetv2_predict.exe), PARENT_venv_win_ACCEPTED=True, PARENT_venv_posix_ACCEPTED=True
[1g] NUL bytes in seg_home & IVN_NNUNET_PREDICT (start/mid/end): PASS
[2] ext=.exe: cmd[0]='C:\\Clinic&Lab\\venv\\Scripts\\nnUNetv2_predict.exe', exe_quoted=False, in_quoted=False, has_unquoted_amp=True
[2] ext=.cmd: cmd[0]='C:\\Clinic&Lab\\venv\\Scripts\\nnUNetv2_predict.cmd', exe_quoted=False, in_quoted=False, has_unquoted_amp=True
[2] ext=.bat: cmd[0]='C:\\Clinic&Lab\\venv\\Scripts\\nnUNetv2_predict.bat', exe_quoted=False, in_quoted=False, has_unquoted_amp=True
[2b] .cmd with spaces+quoted-last-arg starts_quote=True ends_quote=True
[3] PYTHONPATH os.pathsep (';' on Windows, ':' on POSIX) & PYTHONUTF8=1: PASS
[4a] _model_version NUL (start/mid/end/sole) & bad types on bound + legacy: PASS
[4b] Non-dict JSON roots ([], 123, 'v1', null, true, false) -> RealSampleError (no AttributeError): PASS
[4c] Corrupt seg_meta.json outcomes: {'corrupt_json': 'JSONDecodeError: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)', 'empty_file': 'JSONDecodeError: Expecting value: line 1 column 1 (char 0)', 'bad_utf8': "UnicodeDecodeError: 'utf-16-le' codec can't decode byte 0x00 in position 2: truncated data"}
[4d] Valid bound load + draft_ai enforcement + SHA-256 tamper rejection: PASS
=== AUDIT V2-51 PROBE COMPLETE ===
```

*(Bản chạy trên `.venv` Python 3.14.6 cho cùng kết quả trên toàn bộ 12 hạng mục, exit `0`.)*

### 4.3. Pytest bộ liên quan (12 tệp, `-q -n 1`, qua `resource_guard.py`)

Tệp chạy: `tests/test_v2_51_windows_segmentation_exe.py`, `tests/test_v2_45_cache_and_panel_guards.py`, `tests/test_v2_26_launcher.py`, `tests/test_v2_05_labels_state_cancel.py`, `tests/test_audit_v205.py`, `tests/test_audit_v215.py`, `tests/test_seg_runner.py`, `slicer/ImplantVN/tests/test_real_chain_e2e.py`, `slicer/ImplantVN/tests/test_real_sample.py`, `slicer/ImplantVN/tests/test_v2_15_clinic_import.py`, `tests/test_v2_19_hardening.py`, `tests/test_audit_v219.py`.

```text
326 passed in 10.64s
```

### 4.4. `PythonSlicer` 3.9.10 trên `real_lower` & `real_upper` và `scripts/clinic_preflight.py --json`

```text
PythonSlicer: 3.9.10 ivn.__file__: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V251/ivn/__init__.py
real_lower: case_id=BLUESKY-LOWER-f8423c45 dims=(450, 550, 550) masks=['lower_teeth', 'mandible', 'mandibular_canal', 'maxilla_skull', 'upper_teeth'] review_status=draft_ai model_version='DentalSegmentator@Zenodo10829675-v100' step2_avail=False step3_avail=False manifest_sha256_unchanged=True
real_upper: case_id=BLUESKY-UPPER-7810e2b7 dims=(262, 394, 394) masks=['lower_teeth', 'mandible', 'mandibular_canal', 'maxilla_skull', 'upper_teeth'] review_status=draft_ai model_version='DentalSegmentator@Zenodo10829675-v100' step2_avail=False step3_avail=False manifest_sha256_unchanged=True
local _segmentator_paths OK: nnUNetv2_predict results_exists= True
```

`scripts/clinic_preflight.py --json` (exit `0`, 21s):

```json
{
  "runtime_ok": true,
  "utf8_ok": true,
  "dental_segmentator": false,
  "local_predictor": true,
  "slicer_version": "5.8.1",
  "device": "cpu",
  "bundles": {
    "real_lower": "ready",
    "real_upper": "ready"
  },
  "platform": "macOS",
  "slicer_found": true,
  "disk_free_gib": 44.2,
  "bundle_dir_found": true,
  "ok": true,
  "nvidia_visible": null,
  "offline_ready": true
}
```

### 4.5. Portability, Windows Readiness & WP Gate

```text
=== PORTABILITY ===
OK: 0 portability violations found.
=== WINDOWS READINESS ===
Windows readiness: 256 files, 0 findings (advisory)
=== WP GATE (base main) ===
OK: WP V2-51 passed anti-shortcut & anti-overfit gate.
=== WP GATE (base 74129d4) ===
OK: WP V2-51 passed anti-shortcut & anti-overfit gate.
```
